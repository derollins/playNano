"""Tests for the ProcessingPipeline class."""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

from playnano import afm_stack
from playnano.afm_stack import AFMImageStack
from playnano.errors import ProcessingError
from playnano.processing.pipeline import ProcessingPipeline, _get_plugin_version


def test_get_plugin_version_missing_module(monkeypatch):
    """Test that _get_plugin_version returns None for missing module."""

    def fn():
        pass

    fn.__module__ = "nonexistent_pkg.submodule"
    assert _get_plugin_version(fn) is None


def test_get_plugin_version_no_module():
    """Test that _get_plugin_version returns None when __module__ is None."""

    def fn():
        pass

    # force inspect.getmodule to return None
    fn.__module__ = None
    assert _get_plugin_version(fn) is None


@pytest.fixture
def toy_stack():
    """Create a small dummy AFMImageStack with mock internals."""
    data = np.ones((3, 4, 4), dtype=float)  # 3 frames of 4x4 pixels
    with tempfile.TemporaryDirectory() as tmpdirname:
        temp_path = Path(tmpdirname)
        # pixel_size_nm=1.0, channel=“h”, dummy metadata
        stack = AFMImageStack(data.copy(), 1.0, "h", temp_path, [{}] * data.shape[0])
        stack.processed = {}

    # Patch resolution and execution methods
    stack._resolve_step = MagicMock(return_value=("filter", lambda frame, **k: frame))
    stack._execute_mask_step = MagicMock()
    stack._execute_filter_step = MagicMock()

    return stack


def test_add_mask_adds_step(toy_stack):
    """Test that adding a mask step correctly appends to the pipeline."""
    pipe = ProcessingPipeline(toy_stack).add_mask("test_mask", threshold=0.5)
    assert pipe.steps == [("test_mask", {"threshold": 0.5})]


def test_add_filter_adds_step(toy_stack):
    """Test that adding a filter step correctly appends to the pipeline."""
    pipe = ProcessingPipeline(toy_stack).add_filter("gauss", sigma=1.0)
    assert pipe.steps == [("gauss", {"sigma": 1.0})]


def test_clear_mask_adds_clear_step(toy_stack):
    """Test that clear_mask adds a 'clear' step to the pipeline."""
    pipe = ProcessingPipeline(toy_stack).clear_mask()
    assert pipe.steps == [("clear", {})]


def test_run_stores_raw_if_not_present(toy_stack):
    """Test that run() snapshots raw data if not already done."""
    toy_stack._resolve_step.return_value = ("filter", lambda *a, **k: a[0])
    toy_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: arr + 1
    )

    pipe = ProcessingPipeline(toy_stack).add_filter("dummy")
    pipe.run()
    assert "raw" in toy_stack.processed
    np.testing.assert_array_equal(toy_stack.processed["raw"], np.ones((3, 4, 4)))


def test_run_updates_stack_data(toy_stack):
    """Test that run() updates the stack's data with the final result."""
    toy_stack._resolve_step.return_value = ("filter", lambda *a, **k: a[0])
    toy_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: arr * 2
    )

    pipe = ProcessingPipeline(toy_stack).add_filter("double")
    pipe.run()

    np.testing.assert_array_equal(toy_stack.data, np.ones((3, 4, 4)) * 2)


def test_run_applies_mask_and_filter(toy_stack):
    """Test that run() applies both mask and filter steps correctly."""
    toy_stack._resolve_step.side_effect = [("mask", "mask_fn"), ("filter", "filter_fn")]

    toy_stack._execute_mask_step.return_value = np.ones((3, 4, 4), dtype=bool)
    toy_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: arr + 10
    )

    pipe = ProcessingPipeline(toy_stack)
    pipe.add_mask("threshold", value=0.5)
    pipe.add_filter("smooth", radius=2)
    result = pipe.run()

    # Extract actual args
    args, kwargs = toy_stack._execute_mask_step.call_args
    assert args[0] == "mask_fn"
    np.testing.assert_array_equal(args[1], np.ones((3, 4, 4)))
    assert kwargs == {"value": 0.5}

    # Also check result shape and content
    assert result.shape == (3, 4, 4)
    assert (result == 11).all()

    np.testing.assert_array_equal(result, np.ones((3, 4, 4)) + 10)


def test_run_applies_3D_filter_and_plugin(toy_stack, monkeypatch):
    """Test that run() applies 3D video_filter and video_plugin steps."""
    # Arrange: resolve first as video_filter, then as video_plugin
    toy_stack._resolve_step.side_effect = [
        ("video_filter", "video_filter_fn"),
        ("video_plugin", "video_plugin_fn"),
    ]

    # Each 3D step will add +10 to the whole stack → total +20
    def fake_exec(video_fn, arr, **kwargs):
        # sanity check: the function identifier we get matches our side_effect list
        assert video_fn in ("video_filter_fn", "video_plugin_fn")
        return arr + 10

    monkeypatch.setattr(
        toy_stack,
        "_execute_video_processing_step",
        Mock(side_effect=fake_exec),
    )

    # Keep a copy of the original data for expectations
    original = toy_stack.data.copy()

    # Act
    pipe = ProcessingPipeline(toy_stack)
    pipe.add_filter("video_filter_step")  # name is arbitrary; _resolve_step is mocked
    pipe.add_filter("video_plugin_step")
    result = pipe.run()

    # Assert: two applications of +10
    np.testing.assert_array_equal(result, original + 20)
    np.testing.assert_array_equal(toy_stack.data, original + 20)

    # Ensure we called the 3D executor twice and the first call used the original array
    assert toy_stack._execute_video_processing_step.call_count == 2
    (
        video_filter_fn_arg,
        video_filter_arr_arg,
    ), video_filter_kwargs = toy_stack._execute_video_processing_step.call_args_list[0]

    assert video_filter_fn_arg == "video_filter_fn"
    np.testing.assert_array_equal(video_filter_arr_arg, original)
    assert video_filter_kwargs == {}

    # And the second call receives the once-processed array (original + 10)
    (
        video_plugin_fn_arg,
        video_plugin_arr_arg,
    ), video_plugin_kwargs = toy_stack._execute_video_processing_step.call_args_list[1]
    assert video_plugin_fn_arg == "video_plugin_fn"
    np.testing.assert_array_equal(video_plugin_arr_arg, original + 10)
    assert video_plugin_kwargs == {}


def test_run_single_step_stack_edit(monkeypatch, tmp_path):
    """Test _run_single_step correctly delegates stack_edit step to its handler."""
    # Minimal stack + pipeline
    data = np.ones((3, 4, 4))
    stack = AFMImageStack(data.copy(), 1.0, "h", tmp_path, [{}] * 3)
    pipe = ProcessingPipeline(stack)

    # Step inputs to _run_single_step(...)
    step_idx = 1
    step_name = "drop_custom"
    arr = data.copy()
    mask = np.zeros_like(arr, dtype=bool)

    # Force resolution to a stack_edit step with a dummy callable
    dummy_edit_fn = object()  # we only pass it through; not called here
    monkeypatch.setattr(
        stack, "_resolve_step", lambda name: ("stack_edit", dummy_edit_fn)
    )

    # Prepare a fake handler return (what the handler would produce)
    new_arr = arr[:2]  # simulate dropping frames
    new_mask = None  # typical after structural edit

    # Spy/Mock _handle_stack_edit_step to ensure it’s invoked correctly
    with patch.object(
        pipe, "_handle_stack_edit_step", return_value=(new_arr, new_mask)
    ) as mock_handle:
        out_arr, out_mask = pipe._run_single_step(
            step_idx=step_idx,
            step_name=step_name,
            arr=arr,
            kwargs={},
            mask=mask,
        )

        # Assert delegation occurred with the exact arguments
        mock_handle.assert_called_once()
        call_args, call_kwargs = mock_handle.call_args
        # Positional args in order:
        assert call_args[0] == step_idx
        assert call_args[1] == step_name
        assert call_args[2] is dummy_edit_fn
        np.testing.assert_array_equal(call_args[3], arr)
        # The last arg is kwargs (a dict the pipeline passes along)
        assert isinstance(call_args[5], dict)

        # The outputs from the handler are returned unchanged
        np.testing.assert_array_equal(out_arr, new_arr)
        assert out_mask is new_mask


def test_run_single_step_unrecognized_step_type_raises(monkeypatch, tmp_path):
    """An unrecognised step type stops the run instead of being skipped."""
    data = np.zeros((2, 3, 3))
    stack = AFMImageStack(data.copy(), 1.0, "h", tmp_path, [{}] * 2)
    pipe = ProcessingPipeline(stack)

    step_idx = 2
    step_name = "unknown_step"
    arr = data.copy()
    mask = np.ones_like(arr, dtype=bool)  # any mask

    # Force unrecognized step_type
    monkeypatch.setattr(
        stack, "_resolve_step", lambda name: ("weird_step_type", lambda *a, **k: None)
    )

    with pytest.raises(
        ProcessingError, match="Unrecognized step type 'weird_step_type'"
    ):
        pipe._run_single_step(
            step_idx=step_idx, step_name=step_name, arr=arr, kwargs={}, mask=mask
        )


def test_clear_mask_resets_mask(toy_stack):
    """Test that clear_mask resets the current mask to None."""
    toy_stack._resolve_step.side_effect = [
        ("mask", "mask_fn"),
        ("clear", None),
        ("filter", "filter_fn"),
    ]

    toy_stack._execute_mask_step.return_value = np.zeros((3, 4, 4), dtype=bool)
    toy_stack._execute_filter_step.side_effect = lambda fn, arr, mask, name, **kwargs: (
        arr + 2 if mask is None else arr
    )  # noqa: E501

    pipe = ProcessingPipeline(toy_stack)
    pipe.add_mask("mask1").clear_mask().add_filter("add_2")
    result = pipe.run()

    # The filter should be applied with mask = None after clearing
    assert result[0, 0, 0] == 3  # 1 (original) + 2 (filter)


def test_multiple_filters_chain(toy_stack):
    """Test that multiple filter steps are applied in sequence."""
    toy_stack._resolve_step.side_effect = [("filter", "f1"), ("filter", "f2")]

    first_out = np.ones((3, 4, 4)) * 2
    second_out = np.ones((3, 4, 4)) * 4

    toy_stack._execute_filter_step.side_effect = [first_out, second_out]

    pipe = ProcessingPipeline(toy_stack)
    pipe.add_filter("double1").add_filter("double2")
    result = pipe.run()

    np.testing.assert_array_equal(toy_stack.processed["step_1_double1"], first_out)
    np.testing.assert_array_equal(toy_stack.processed["step_2_double2"], second_out)
    np.testing.assert_array_equal(result, second_out)


def test_pipeline_preserves_step_order(toy_stack):
    """Test that steps are preserved in the order they were added."""
    pipe = ProcessingPipeline(toy_stack)
    pipe.add_mask("m1", level=1).clear_mask().add_filter("f1", sigma=2)

    expected_steps = [("m1", {"level": 1}), ("clear", {}), ("f1", {"sigma": 2})]
    assert pipe.steps == expected_steps


def test_run_does_not_override_raw_if_present(toy_stack):
    """Test that run() does not override 'raw' if it already exists."""
    toy_stack.processed["raw"] = np.zeros((3, 4, 4))
    toy_stack._resolve_step.return_value = ("filter", "f")
    toy_stack._execute_filter_step.side_effect = lambda *args, **kwargs: toy_stack.data

    pipe = ProcessingPipeline(toy_stack).add_filter("noop")
    pipe.run()
    # Ensure "raw" was untouched
    np.testing.assert_array_equal(toy_stack.processed["raw"], np.zeros((3, 4, 4)))


def make_toy_stack():
    """Create a simple 3D AFMImageStack for testing."""
    # A 3-frame, 4×4 stack with a simple pattern
    data = np.zeros((3, 4, 4), dtype=float)
    data[0] = np.arange(16).reshape(4, 4)
    data[1] = np.arange(16, 32).reshape(4, 4)
    data[2] = np.arange(32, 48).reshape(4, 4)
    with tempfile.TemporaryDirectory() as tmpdirname:
        temp_path = Path(tmpdirname)
        # pixel_size_nm=1.0, channel=“h”, dummy metadata
        return AFMImageStack(data.copy(), 1.0, "h", temp_path, [{}] * data.shape[0])


def test_pipeline_invalid_step_raises():
    """Test that an invalid step raises a ValueError."""
    stack = make_toy_stack()
    pipeline = ProcessingPipeline(stack)
    with pytest.raises(ValueError, match="nonexistent_filter"):
        pipeline.add_filter("nonexistent_filter")  # fails when added, not at run


def test_pipeline_combines_multiple_masks():
    """Test that pipeline combines masks without clear."""
    # Create dummy 3D data: 2 frames of 4x4
    data = np.zeros((2, 4, 4), dtype=bool)

    # Create fake mask outputs
    mask1 = np.zeros_like(data)
    mask1[:, 0:2, 0:2] = True  # top-left

    mask2 = np.zeros_like(data)
    mask2[:, 2:4, 2:4] = True  # bottom-right

    # Setup mock AFMImageStack
    stack = MagicMock(spec=AFMImageStack)
    stack.provenance = {}
    stack.provenance["processing"] = {}
    stack.provenance["processing"]["steps"] = []
    stack.provenance["processing"]["keys_by_name"] = []
    stack.data = data.copy()
    stack.processed = {}
    stack.masks = {}
    stack.frame_metadata = [{}, {}]
    stack.state_backups = {}

    def resolve_step_mock(name):
        """Return 'mask' type and dummy function for both mask steps."""
        return ("mask", lambda d, **kwargs: mask1 if name == "mask1" else mask2)

    stack._resolve_step.side_effect = resolve_step_mock
    stack._execute_mask_step.side_effect = lambda fn, d, **kwargs: fn(d, **kwargs)

    # Create pipeline and add two mask steps
    pipeline = ProcessingPipeline(stack)
    pipeline.add_mask("mask1").add_mask("mask2")

    # Run the pipeline
    pipeline.run()

    # Check if two masks are stored
    assert len(stack.masks) == 2

    # Check the last mask is a logical OR of both
    combined_key = list(stack.masks)[-1]
    combined_mask = stack.masks[combined_key]
    expected = np.logical_or(mask1, mask2)
    np.testing.assert_array_equal(combined_mask, expected)

    # Check naming pattern
    assert "mask2" in combined_key


def test_mask_overlay_fallback_name_without_error():
    """Test that if no previous mask is found when overlaying 'overlay' is used."""
    data = np.zeros((2, 4, 4), dtype=bool)

    # Initial mask
    mask1 = np.zeros_like(data)
    mask1[:, 0:2, 0:2] = True

    # Second mask to overlay
    mask2 = np.zeros_like(data)
    mask2[:, 2:4, 2:4] = True

    stack = MagicMock(spec=AFMImageStack)
    stack.provenance = {}
    stack.provenance["processing"] = {}
    stack.provenance["processing"]["steps"] = []
    stack.provenance["processing"]["keys_by_name"] = []
    stack.data = data.copy()
    stack.processed = {}
    stack.masks = {}  # <- No previously saved masks
    stack.frame_metadata = [{}, {}]
    stack.state_backups = {}

    def resolve_step_mock(name):
        """Mock resolve step."""
        return ("mask", lambda d, **kwargs: mask1 if name == "mask1" else mask2)

    stack._resolve_step.side_effect = resolve_step_mock
    stack._execute_mask_step.side_effect = lambda fn, d, **kwargs: fn(d, **kwargs)

    pipeline = ProcessingPipeline(stack)
    pipeline.add_mask("mask1").add_mask("mask2")

    # Run and ensure no error occurs
    result = pipeline.run()

    assert result.shape == data.shape
    assert len(stack.masks) == 2
    mask_key = list(stack.masks)[-1]
    assert "overlay" in mask_key or "mask2" in mask_key


def test_mask_overlay_raises_value_error_if_previous_mask_missing():
    """Test that an value error is raised if previous mask isn't found."""
    data = np.zeros((2, 4, 4), dtype=bool)

    mask1 = np.zeros_like(data)
    mask2 = np.zeros_like(data)
    mask2[:, 2:4, 2:4] = True

    stack = MagicMock(spec=AFMImageStack)
    stack.provenance = {}
    stack.provenance["processing"] = {}
    stack.provenance["processing"]["steps"] = []
    stack.provenance["processing"]["keys_by_name"] = []
    stack.data = data.copy()
    stack.processed = {}
    stack.frame_metadata = [{}, {}]
    stack.state_backups = {}

    # Use a MagicMock instead of a real dict so we can mock __setitem__
    mock_masks = MagicMock()
    stack.masks = mock_masks

    def resolve_step_mock(name):
        """Mock resolve steps."""
        return ("mask", lambda d, **kwargs: mask1 if name == "mask1" else mask2)

    stack._resolve_step.side_effect = resolve_step_mock
    stack._execute_mask_step.side_effect = lambda fn, d, **kwargs: fn(d, **kwargs)

    pipeline = ProcessingPipeline(stack)
    pipeline.add_mask("mask1").add_mask("mask2")

    def broken_mask_assign(key, value):
        """Simulate failure when attempting to assign fallback overlay mask."""
        if "overlay" in key:
            raise ValueError("Previous mask not accessible.")

    mock_masks.__setitem__.side_effect = broken_mask_assign

    # The ValueError stops the run, and is kept as the cause
    with pytest.raises(ProcessingError, match="Previous mask not accessible") as exc:
        pipeline.run()
    assert isinstance(exc.value.__cause__, ValueError)


@pytest.fixture
def mock_stack():
    """Fixture for a mock AFMImageStack with dummy data and empty state."""
    stack = MagicMock()
    stack.data = np.ones((2, 4, 4), dtype=float)
    stack.processed = {}
    stack.masks = {}
    stack.provenance = {}
    stack.provenance["processing"] = {"steps": [], "keys_by_name": []}
    return stack


def test_stack_provenance_processing_steps_recorded(mock_stack):
    """Test that processing history records filter name and snapshot key."""

    def dummy_filter(data, **kwargs):
        """Dummies a filter."""
        return data + 1

    mock_stack._resolve_step.return_value = ("filter", dummy_filter)
    mock_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: fn(arr, **kwargs)
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_filter("add_one", amount=1)
    result = pipeline.run()  # noqa

    assert "steps" in mock_stack.provenance["processing"].keys()
    assert "keys_by_name" in mock_stack.provenance["processing"].keys()
    history = mock_stack.provenance["processing"]["steps"]
    assert isinstance(history, list)
    assert history[0]["name"] == "add_one"
    assert "processed_key" in history[0]
    key = history[0]["processed_key"]
    assert key in mock_stack.processed
    assert np.allclose(mock_stack.processed[key], 2.0)


def test_mask_step_records_correct_key(mock_stack):
    """Test that a mask step records its key and output correctly."""

    def dummy_mask(data, **kwargs):
        """Dummies a mask."""
        mask = np.zeros_like(data, dtype=bool)
        mask[:, :2, :2] = True
        return mask

    mock_stack._resolve_step.return_value = ("mask", dummy_mask)
    mock_stack._execute_mask_step.side_effect = lambda fn, arr, **kwargs: fn(
        arr, **kwargs
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_mask("mask_top_left")
    pipeline.run()

    history = mock_stack.provenance["processing"]["steps"]
    assert history[0]["name"] == "mask_top_left"
    assert "mask_key" in history[0]
    key = history[0]["mask_key"]
    assert key in mock_stack.masks
    assert np.any(mock_stack.masks[key])


def test_mask_overlay_combines_masks(mock_stack):
    """Test that applying two masks overlays them using logical OR."""

    def mask1(data, **kwargs):
        """Add mask for testing."""
        m = np.zeros_like(data, dtype=bool)
        m[:, 0, 0] = True
        return m

    def mask2(data, **kwargs):
        """Add mask for testing."""
        m = np.zeros_like(data, dtype=bool)
        m[:, 1, 1] = True
        return m

    def resolve_step(name):
        """Resolve test for testing."""
        if name == "mask1":
            return ("mask", mask1)
        else:
            return ("mask", mask2)

    mock_stack._resolve_step.side_effect = resolve_step
    mock_stack._execute_mask_step.side_effect = lambda fn, arr, **kwargs: fn(
        arr, **kwargs
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_mask("mask1").add_mask("mask2")
    pipeline.run()

    assert len(mock_stack.masks) == 2
    keys = list(mock_stack.masks.keys())
    combined = mock_stack.masks[keys[1]]
    assert combined[:, 0, 0].all()
    assert combined[:, 1, 1].all()


def test_processing_keys_by_name_structure(mock_stack):
    """Test that processing_keys_by_name groups step keys by name."""

    def dummy_filter(data, **kwargs):
        return data * 2

    mock_stack._resolve_step.return_value = ("filter", dummy_filter)
    mock_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: fn(arr, **kwargs)
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_filter("scale")
    pipeline.add_filter("scale")
    pipeline.run()

    keymap = mock_stack.provenance["processing"]["keys_by_name"]
    assert "scale" in keymap
    assert isinstance(keymap["scale"], list)
    assert len(keymap["scale"]) == 2

    for key in keymap["scale"]:
        assert key in mock_stack.processed


def test_clear_mask_records_history(mock_stack):
    """Test that a 'clear' step is logged with step_type and cleared flag."""
    mock_stack._resolve_step.return_value = ("clear", None)

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.clear_mask()
    pipeline.run()

    history = mock_stack.provenance["processing"]["steps"]
    assert len(history) == 1
    assert history[0]["step_type"] == "clear"
    assert history[0].get("mask_cleared", False) is True


def test_filter_step_exception_is_raised_and_logged(caplog):
    """A failing filter stops the run with ProcessingError, and the stop is logged."""

    def broken_filter(data, **kwargs):
        raise RuntimeError("Intentional failure")

    # Mock AFMImageStack
    stack = MagicMock()
    stack.data = np.ones((2, 4, 4), dtype=float)
    stack.processed = {}
    stack.masks = {}
    stack.frame_metadata = [{}, {}]
    stack.state_backups = {}
    stack.provenance = {"processing": {"steps": [], "keys_by_name": {}}}

    # Proper mocking: pipeline will resolve step to a function,
    # and _execute_filter_step will CALL that function
    stack._resolve_step.return_value = ("filter", broken_filter)
    stack._execute_filter_step.side_effect = lambda fn, arr, mask, name, **kwargs: fn(
        arr, **kwargs
    )

    pipeline = ProcessingPipeline(stack)
    pipeline.add_filter("broken_step")

    # Run and check that the exception is raised
    with pytest.raises(ProcessingError, match="Intentional failure") as exc:
        pipeline.run()
    assert isinstance(exc.value.__cause__, RuntimeError)

    # Verify the stop was logged
    error_logs = [
        record.message for record in caplog.records if record.levelname == "ERROR"
    ]
    assert any("stopped at step 1 of 1 ('broken_step')" in m for m in error_logs)


def test_stack_data_matches_final_history_output(mock_stack):
    """Test that stack.data matches the final output and is stored."""

    def dummy_filter(data, **kwargs):
        """Dummies a filter."""
        return data + 42

    mock_stack._resolve_step.return_value = ("filter", dummy_filter)
    mock_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: fn(arr)
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_filter("add_42")
    final_result = pipeline.run()

    # Get final snapshot key from history
    last_step = mock_stack.provenance["processing"]["steps"][-1]
    key = last_step["processed_key"]
    assert np.allclose(mock_stack.processed[key], final_result)
    assert np.allclose(mock_stack.data, final_result)


def test_history_length_matches_steps(mock_stack):
    """Test that each step added corresponds to a history entry."""
    mock_stack._resolve_step.return_value = ("filter", lambda d, **kwargs: d + 1)
    mock_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: fn(arr)
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_filter("step1")
    pipeline.add_filter("step2")
    pipeline.add_filter("step3")
    pipeline.run()
    assert len(mock_stack.provenance["processing"]["steps"]) == 3
    names = [step["name"] for step in mock_stack.provenance["processing"]["steps"]]
    assert names == ["step1", "step2", "step3"]


def test_all_snapshot_keys_are_unique(mock_stack):
    """Test that all step keys in processing history are unique."""
    mock_stack._resolve_step.return_value = ("filter", lambda d, **kwargs: d)
    mock_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: fn(arr)
    )

    pipeline = ProcessingPipeline(mock_stack)
    for _ in range(5):
        pipeline.add_filter("noop")
    pipeline.run()

    keys = [
        step["processed_key"] for step in mock_stack.provenance["processing"]["steps"]
    ]
    assert len(keys) == len(set(keys))  # No duplicates


def test_processing_keys_by_name_handles_duplicates(mock_stack):
    """Test that repeated step names produce multiple distinct keys."""

    def dummy_filter(data, **kwargs):
        """Dummies a filter."""
        return data + kwargs.get("offset", 0)

    mock_stack._resolve_step.return_value = ("filter", dummy_filter)
    mock_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: fn(arr, **kwargs)
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_filter("adjust", offset=1)
    pipeline.add_filter("adjust", offset=2)
    pipeline.run()

    keys = mock_stack.provenance["processing"]["keys_by_name"]["adjust"]
    print(keys)
    assert len(keys) == 2
    assert keys[0] != keys[1]


def test_pipeline_restores_existing_state_backup(mock_stack):
    """Ensure existing state_backup is preserved after run."""
    mock_stack.state_backup = {"foo": "bar"}
    mock_stack._resolve_step.return_value = ("filter", lambda d, **k: d)
    mock_stack._execute_filter_step.side_effect = (
        lambda fn, arr, mask, name, **kwargs: fn(arr, **kwargs)
    )

    pipeline = ProcessingPipeline(mock_stack)
    pipeline.add_filter("noop")
    pipeline.run()
    assert mock_stack.state_backup == {"foo": "bar"}


def test_get_step_version_direct_version(toy_stack):
    """Test that a function with __version__ attribute returns it."""
    pipeline = ProcessingPipeline(toy_stack)

    def fn():
        return lambda x: x

    fn.__version__ = "1.2.3"
    assert pipeline._get_step_version(fn, "filter") == "1.2.3"


def test_get_step_version_none(toy_stack):
    """Test that a function without version info returns None."""
    pipeline = ProcessingPipeline(toy_stack)

    def fn():
        return lambda x: x

    assert pipeline._get_step_version(fn, "filter") is None


# ----------------------------
# _handle_video_filter_step
# ----------------------------


def test_handle_video_filter_step(toy_stack, monkeypatch):
    """Test that a video filter step processes data and records history."""
    data = np.ones((2, 3, 3))
    pipeline = ProcessingPipeline(toy_stack)
    toy_stack.data = data.copy()

    # fake video processing function
    def fake_video_fn(stack, arr, **kwargs):
        return arr + 1  # modify array

    step_record = {}
    kwargs = {"param": 42}

    # monkeypatch stack method
    monkeypatch.setattr(toy_stack, "_execute_video_processing_step", fake_video_fn)
    mask = toy_stack.data > 0.5
    out, out_mask = pipeline._handle_video_filter_step(
        step_idx=1,
        step_name="video_filter_test",
        fn=fake_video_fn,
        arr=toy_stack.data,
        mask=mask,
        step_record=step_record,
        kwargs=kwargs,
    )

    # verify output array and mask
    np.testing.assert_array_equal(out, data + 1)
    np.testing.assert_array_equal(out_mask, mask)

    # verify processed key added
    key = "step_1_video_filter_test"
    np.testing.assert_array_equal(toy_stack.processed[key], data + 1)
    assert step_record["processed_key"] == key
    assert step_record["output_summary"]["shape"] == data.shape
    assert step_record["output_summary"]["dtype"] == str(data.dtype)
    assert toy_stack.provenance["processing"]["steps"][-1] is step_record


# ----------------------------
# _handle_stack_edit_step
# ----------------------------


def test_handle_stack_edit_step_drop_frames(toy_stack, monkeypatch):
    """Test that a drop_frames step processes data and records history."""
    data = np.ones((3, 3))
    pipeline = ProcessingPipeline(toy_stack)
    toy_stack.data = data.copy()

    def drop_fn(stack, arr, **kwargs):
        return arr * 2

    monkeypatch.setattr(toy_stack, "_execute_stack_edit_step", drop_fn)

    step_record = {}
    kwargs = {"indices_to_drop": [0]}
    out, mask = pipeline._handle_stack_edit_step(
        step_idx=1,
        step_name="drop_frames",
        fn=drop_fn,
        arr=toy_stack.data,
        step_record=step_record,
        kwargs=kwargs,
    )

    np.testing.assert_array_equal(out, data * 2)
    assert mask is None
    key = "step_1_drop_frames"
    np.testing.assert_array_equal(toy_stack.processed[key], data * 2)
    assert step_record["processed_key"] == key
    assert step_record["output_summary"]["stack_edit_function_used"] == "drop_frames"
    assert step_record["output_summary"]["delegated_to"] is None


def test_handle_stack_edit_step_delegation(toy_stack, monkeypatch):
    """Test that a stack edit step delegating to drop_frames works correctly."""
    data = np.ones((3, 3))
    pipeline = ProcessingPipeline(toy_stack)
    toy_stack.data = data.copy()

    # non-drop_frames function returns indices
    def fake_edit(arr, **kwargs):
        return [0, 1]

    # fake drop_frames function doubles array
    def drop_fn(stack, arr, **kwargs):
        return arr * 2

    # monkeypatch stack methods
    monkeypatch.setattr(toy_stack, "_execute_stack_edit_step", drop_fn)
    monkeypatch.setattr(
        toy_stack, "_resolve_step", lambda name: ("stack_edit", drop_fn)
    )

    step_record = {}
    kwargs = {"foo": "bar"}

    out, mask = pipeline._handle_stack_edit_step(
        step_idx=2,
        step_name="remove_some",
        fn=fake_edit,
        arr=toy_stack.data,
        step_record=step_record,
        kwargs=kwargs,
    )

    np.testing.assert_array_equal(out, data * 2)
    assert mask is None
    key = "step_2_drop_frames"
    np.testing.assert_array_equal(toy_stack.processed[key], data * 2)
    assert step_record["processed_key"] == key
    assert step_record["output_summary"]["stack_edit_function_used"] == "remove_some"
    assert step_record["output_summary"]["delegated_to"] == "drop_frames"


def test_handle_stack_edit_step_invalid_return(toy_stack, monkeypatch):
    """Test that a stack edit step returning invalid type raises TypeError."""
    pipeline = ProcessingPipeline(toy_stack)

    def bad_fn(data, **kwargs):
        return "not a list or array"

    with pytest.raises(TypeError):
        pipeline._handle_stack_edit_step(
            step_idx=1,
            step_name="bad_edit",
            fn=bad_fn,
            arr=toy_stack.data,
            step_record={},
            kwargs={},
        )


def test_snapshot_raw_and_step_results(monkeypatch):
    """The raw data is kept, and each step's result is stored under its own key."""
    data = np.ones((2, 2, 2))
    stack = AFMImageStack(
        data=data.copy(),
        pixel_size_nm=1.0,
        channel="ch",
        file_path=".",
        frame_metadata=[{}, {}],
    )

    # Define a trivial processing function that doubles every pixel
    def double(arr, **kwargs):
        return arr * 2

    # Monkeypatch the FILTER_MAP to include our custom filter
    monkeypatch.setitem(afm_stack.FILTER_MAP, "doubled", double)
    monkeypatch.setitem(afm_stack.FILTER_MAP, "quadrupled", double)

    ProcessingPipeline(stack).add_filter("doubled").add_filter("quadrupled").run()
    np.testing.assert_array_equal(stack.processed["raw"], data)
    np.testing.assert_array_equal(stack.processed["step_1_doubled"], data * 2)
    np.testing.assert_array_equal(stack.processed["step_2_quadrupled"], data * 4)
    np.testing.assert_array_equal(stack.data, data * 4)


@pytest.mark.parametrize("step_type", ["video_filter", "video_plugin"])
def test_video_step_runs_on_real_stack(monkeypatch, step_type):
    """A video filter or video plugin gets the whole stack and its result is stored."""
    data = np.ones((2, 3, 3))
    stack = AFMImageStack(data.copy(), 1.0, "h", ".", [{}] * 2)

    def fake_video_step(arr, **kwargs):
        return arr * 5

    monkeypatch.setattr(
        stack, "_resolve_step", lambda step: (step_type, fake_video_step)
    )

    result = ProcessingPipeline(stack).add_filter("my_video_step").run()

    np.testing.assert_array_equal(result, data * 5)
    np.testing.assert_array_equal(stack.processed["step_1_my_video_step"], data * 5)


def test_processing_stack_edit(monkeypatch):
    """A custom stack edit returns indices, and the pipeline drops those frames."""
    data = np.ones((4, 3, 3))
    stack = AFMImageStack(data.copy(), 1.0, "h", ".", [{}] * 4)

    # Stack edits other than drop_frames return the indices of the frames to drop
    def fake_edit(arr, **kwargs):
        return [2, 3]

    real_resolve = stack._resolve_step  # drop_frames is still looked up for real
    monkeypatch.setattr(
        stack,
        "_resolve_step",
        lambda step: (
            ("stack_edit", fake_edit) if step == "drop_custom" else real_resolve(step)
        ),
    )

    out = ProcessingPipeline(stack).add_filter("drop_custom").run()

    # Assertions
    assert out.shape == (2, 3, 3)
    assert stack.data.shape == (2, 3, 3)
    assert len(stack.frame_metadata) == 2  # metadata kept in sync
    assert "step_1_drop_frames" in stack.processed  # stored as the delegated edit
    assert (
        stack.state_backups["frame_metadata_before_edit"] == [{"timestamp": None}] * 4
    )


@patch("playnano.afm_stack.MASK_MAP", {"mask_dummy": lambda frame, **kwargs: frame > 0})
@patch(
    "playnano.afm_stack.FILTER_MAP", {"filter_dummy": lambda frame, **kwargs: frame + 2}
)
def test_clear_mask_filter_sequence(monkeypatch):
    """Test 'clear' step resets mask, 'mask' sets new mask, 'filter' applies it."""
    arr = np.ones((2, 3, 3))
    stack = AFMImageStack(arr.copy(), 1.0, "h", ".", [{}] * 2)

    # Spy on private methods
    with (
        patch.object(
            stack, "_execute_mask_step", wraps=stack._execute_mask_step
        ) as mock_mask,
        patch.object(
            stack, "_execute_filter_step", wraps=stack._execute_filter_step
        ) as mock_filter,
    ):
        ppipe = ProcessingPipeline(stack)
        ppipe.add_filter("clear").add_filter("mask_dummy").add_filter("filter_dummy")
        result = ppipe.run()

        assert mock_mask.called
        assert mock_filter.called

        # Output should reflect +2 applied to all (from dummy filter)
        np.testing.assert_array_equal(result, arr + 2)
        assert "step_3_filter_dummy" in stack.processed


# --- Failed steps and wrong parameters ---


def _real_stack(n: int = 6) -> AFMImageStack:
    """Return an n-frame 32 x 32 stack of random heights with timestamps."""
    rng = np.random.default_rng(0)
    return AFMImageStack(
        rng.normal(size=(n, 32, 32)),
        1.0,
        "height",
        "x.h5",
        [{"timestamp": float(i)} for i in range(n)],
    )


def _state(stack: AFMImageStack) -> tuple:
    """Return what a run can change, in a form that can be compared."""
    import copy

    return (
        stack.data.copy(),
        {k: v.copy() for k, v in stack.processed.items()},
        {k: v.copy() for k, v in stack.masks.items()},
        copy.deepcopy(stack.frame_metadata),
        copy.deepcopy(stack.state_backups),
        copy.deepcopy(stack.provenance["processing"]),
    )


def _assert_same_state(a: tuple, b: tuple) -> None:
    """Assert two _state() results are equal."""
    np.testing.assert_array_equal(a[0], b[0])
    for i in (1, 2):
        assert a[i].keys() == b[i].keys()
        for key in a[i]:
            np.testing.assert_array_equal(a[i][key], b[i][key])
    assert a[3:] == b[3:]


@pytest.mark.parametrize(
    "name, kwargs, bad",
    [
        ("gaussian_filter", {"sigmaa": 9}, "sigmaa"),
        ("mask_threshold", {"thresold": 1}, "thresold"),
        ("align_frames", {"refrence_frame": 0}, "refrence_frame"),
        ("drop_frames", {"indices_to_drop": [0], "indices": [1]}, "indices"),
    ],
)
def test_unknown_parameter_raises_when_step_is_added(name, kwargs, bad):
    """A misspelt parameter raises TypeError at add time, listing the valid ones."""
    pipeline = ProcessingPipeline(_real_stack())
    with pytest.raises(TypeError, match=f"'{bad}'") as exc:
        pipeline.add_filter(name, **kwargs)
    assert "Its parameters are:" in str(exc.value)
    assert pipeline.steps == []


def test_unknown_parameter_message_lists_accepted_parameters():
    """The error for gaussian_filter names sigma, its only parameter."""
    with pytest.raises(TypeError, match="Its parameters are: sigma."):
        ProcessingPipeline(_real_stack()).add_filter("gaussian_filter", sigmaa=9)


def test_missing_required_parameter_raises_when_step_is_added():
    """drop_frames without indices_to_drop raises at add time."""
    with pytest.raises(TypeError, match="missing a required argument"):
        ProcessingPipeline(_real_stack()).add_filter("drop_frames")


def test_clear_rejects_parameters():
    """The clear step takes no parameters."""
    with pytest.raises(TypeError, match="'clear' takes no parameters"):
        ProcessingPipeline(_real_stack()).add_filter("clear", everything=True)


def test_step_taking_any_keyword_accepts_any_parameter(monkeypatch):
    """A step with **kwargs (for example a plugin) is not restricted."""
    stack = _real_stack(2)
    monkeypatch.setitem(afm_stack.FILTER_MAP, "any_kwargs", lambda frame, **kw: frame)
    ProcessingPipeline(stack).add_filter("any_kwargs", anything=1).run()
    assert stack.provenance["processing"]["steps"][0]["params"] == {"anything": 1}


def test_every_built_in_step_can_be_added_with_its_defaults():
    """Only the stack edits that need indices have required parameters."""
    needs_arguments = {"drop_frames", "drop_frame_range", "select_frames"}
    names = (
        list(afm_stack.FILTER_MAP)
        + list(afm_stack.MASK_MAP)
        + list(afm_stack.VIDEO_FILTER_MAP)
        + list(afm_stack.STACK_EDIT_MAP)
    )
    for name in names:
        pipeline = ProcessingPipeline(_real_stack())
        if name in needs_arguments:
            with pytest.raises(TypeError, match="missing a required argument"):
                pipeline.add_filter(name)
        else:
            pipeline.add_filter(name)


def test_masked_filters_accept_the_same_parameters_as_unmasked():
    """Parameters are checked on the unmasked filter, so each pair must match."""
    import inspect

    for name, masked_fn in afm_stack.MASK_FILTERS_MAP.items():
        plain = list(inspect.signature(afm_stack.FILTER_MAP[name]).parameters)
        masked = list(inspect.signature(masked_fn).parameters)
        assert plain[1:] == masked[2:], name  # after (frame) and (frame, mask)


def test_step_out_of_range_parameter_stops_run_and_leaves_stack_unchanged():
    """align_frames with reference_frame=99 on 6 frames raises; nothing changes."""
    stack = _real_stack()
    before = _state(stack)
    pipeline = ProcessingPipeline(stack).add_filter("align_frames", reference_frame=99)
    with pytest.raises(ProcessingError, match="reference_frame") as exc:
        pipeline.run()
    assert isinstance(exc.value.__cause__, ValueError)
    _assert_same_state(_state(stack), before)


def test_failure_after_frame_drop_restores_everything(monkeypatch):
    """A step failing after drop_frames restores frames, metadata and provenance."""
    stack = _real_stack()
    ProcessingPipeline(stack).add_filter("remove_plane").run()  # earlier good run
    before = _state(stack)

    def fails(frame):
        raise RuntimeError("broken")

    monkeypatch.setitem(afm_stack.FILTER_MAP, "fails", fails)
    pipeline = (
        ProcessingPipeline(stack)
        .add_filter("zero_mean")
        .add_mask("mask_threshold", threshold=0.5)
        .add_filter("drop_frames", indices_to_drop=[0, 1])
        .add_filter("fails")
    )
    with pytest.raises(ProcessingError, match="Filter 'fails' failed on frame 0"):
        pipeline.run()
    _assert_same_state(_state(stack), before)
    assert len(stack.frame_metadata) == stack.data.shape[0] == 6


def test_filter_returning_none_stops_the_run(monkeypatch):
    """A filter returning None used to give all-NaN frames recorded as success."""
    stack = _real_stack()
    before = _state(stack)
    monkeypatch.setitem(afm_stack.FILTER_MAP, "in_place", lambda f: None)
    with pytest.raises(ProcessingError, match="returned None for frame 0"):
        ProcessingPipeline(stack).add_filter("in_place").run()
    _assert_same_state(_state(stack), before)
    assert not np.isnan(stack.data).any()


def test_video_step_returning_wrong_dimensions_raises(monkeypatch):
    """A video step must return a 3D array."""
    stack = _real_stack()
    monkeypatch.setitem(afm_stack.VIDEO_FILTER_MAP, "flat", lambda arr, **k: arr[0])
    with pytest.raises(ProcessingError, match="returned an array with 2 dimensions"):
        ProcessingPipeline(stack).add_filter("flat").run()


def test_successful_run_after_failed_run_records_only_its_own_steps(monkeypatch):
    """A failed run leaves no step records behind for the next run to inherit."""
    stack = _real_stack()
    monkeypatch.setitem(
        afm_stack.FILTER_MAP, "fails", lambda f: (_ for _ in ()).throw(KeyError)
    )
    with pytest.raises(ProcessingError):
        ProcessingPipeline(stack).add_filter("remove_plane").add_filter("fails").run()
    ProcessingPipeline(stack).add_filter("zero_mean").run()
    steps = stack.provenance["processing"]["steps"]
    assert [s["name"] for s in steps] == ["zero_mean"]
    assert sorted(stack.processed) == ["raw", "step_1_zero_mean"]


def test_video_step_must_keep_the_number_of_frames(monkeypatch):
    """Removing frames is a stack edit; a video step doing it raises."""
    stack = _real_stack()
    before = _state(stack)
    monkeypatch.setitem(
        afm_stack.VIDEO_FILTER_MAP, "drops_one", lambda arr, **k: arr[1:]
    )
    with pytest.raises(ProcessingError, match="returned 5 frames.*stack edit"):
        ProcessingPipeline(stack).add_filter("drops_one").run()
    _assert_same_state(_state(stack), before)


def test_video_step_may_change_frame_size(monkeypatch):
    """A video step can crop frames, keeping the number of frames."""
    stack = _real_stack()
    monkeypatch.setitem(
        afm_stack.VIDEO_FILTER_MAP, "crop", lambda arr, **k: arr[:, 2:-2, 4:-4]
    )
    ProcessingPipeline(stack).add_filter("crop").run()
    assert stack.data.shape == (6, 28, 24)


def test_video_step_output_convertible_to_array_is_accepted(monkeypatch):
    """A video step returning a nested list of the right shape is converted."""
    stack = _real_stack(2)
    monkeypatch.setitem(
        afm_stack.VIDEO_FILTER_MAP, "as_list", lambda arr, **k: arr.tolist()
    )
    before = stack.data.copy()
    ProcessingPipeline(stack).add_filter("as_list").run()
    assert isinstance(stack.data, np.ndarray)
    np.testing.assert_array_equal(stack.data, before)


def test_provenance_records_the_masked_version_when_it_runs():
    """With a mask active, the record names the masked function and its version."""
    stack = _real_stack(2)
    (
        ProcessingPipeline(stack)
        .add_filter("polynomial_flatten", order=2)
        .add_mask("mask_threshold", threshold=0.5)
        .add_filter("polynomial_flatten", order=2)
        .add_filter("gaussian_filter")  # has no masked version
    ).run()
    unmasked, _, masked, no_variant = stack.provenance["processing"]["steps"]
    assert unmasked["masked"] is False
    assert unmasked["function_module"] == "playnano.processing.filters"
    assert masked["masked"] is True
    assert masked["masked_function"] == "polynomial_flatten_masked"
    assert masked["function_module"] == "playnano.processing.masked_filters"
    assert (
        masked["version"]
        == afm_stack.MASK_FILTERS_MAP["polynomial_flatten"].__version__
    )
    assert no_variant["masked"] is False
    assert "masked_function" not in no_variant


def test_masked_record_uses_masked_version_number(monkeypatch):
    """If the two versions differ, the masked one is recorded."""
    stack = _real_stack(2)

    def flat_masked(frame, mask):
        return frame - frame[~mask].mean() if (~mask).any() else frame

    flat_masked.__version__ = "9.9.9"
    monkeypatch.setitem(afm_stack.MASK_FILTERS_MAP, "zero_mean", flat_masked)
    ProcessingPipeline(stack).add_mask("mask_threshold", threshold=0.5).add_filter(
        "zero_mean"
    ).run()
    record = stack.provenance["processing"]["steps"][1]
    assert record["masked"] is True and record["version"] == "9.9.9"
