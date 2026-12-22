"""Tests for non-square pixels, resampling and pixel-size changes (#155)."""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import tifffile

from playnano.afm_stack import AFMImageStack
from playnano.analysis.modules.particle_region_media_export import _track_pixel_sizes
from playnano.cli.entrypoint import main
from playnano.cli.utils import parse_processing_string
from playnano.io.data_loaders import (
    load_h5_bundle,
    load_npz_bundle,
    load_ome_tiff_stack,
)
from playnano.io.export_data import save_h5_bundle, save_npz_bundle, save_ome_tiff_stack
from playnano.io.formats.read_aris import load_slow_axis_pixel_sizes
from playnano.io.formats.read_h5jpk import (
    _jpk_pixel_to_nm_scaling_h5,
    _jpk_slow_axis_pixel_size_h5,
)
from playnano.io.formats.read_jpk_folder import (
    _slow_axis_pixel_size as _jpk_folder_slow_axis_pixel_size,
)
from playnano.io.formats.read_spm_folder import _slow_axis_pixel_size, parse_spm_header
from playnano.io.loader import load_afm_stack
from playnano.io.pixel_size import (
    _resample_axis,
    check_pixel_sizes,
    frame_pixel_sizes,
    resample_to_square_pixels,
)
from playnano.processing.core import process_stack
from playnano.processing.pipeline import ProcessingPipeline


def _stack(data, pixel_size_x, pixel_size_y, n_frames=None):
    """Make a stack whose frames have the given X and Y pixel sizes."""
    n_frames = data.shape[0] if n_frames is None else n_frames
    metadata = [
        {"frame_pixel_size_nm": pixel_size_x, "frame_pixel_size_y_nm": pixel_size_y}
        for _ in range(n_frames)
    ]
    return AFMImageStack(
        data,
        pixel_size_nm=pixel_size_x,
        channel="height_trace",
        file_path="synthetic.h5-jpk",
        frame_metadata=metadata,
    )


def _warnings(caplog, text):
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and text in record.getMessage()
    ]


# --- Reading the Y pixel size ---------------------------------------------


def test_spm_sample_has_non_square_pixels(resource_path, caplog):
    """The spm_folder_0 sample is a 1 µm square scanned with 512 x 256 pixels."""
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(resource_path / "spm_folder_0", channel="Height")
    assert stack.data.shape[1:] == (256, 512)
    for metadata in stack.frame_metadata:
        assert metadata["frame_pixel_size_nm"] == pytest.approx(1000 / 512)
        assert metadata["frame_pixel_size_y_nm"] == pytest.approx(1000 / 256)
    (warning,) = _warnings(caplog, "pixels are not square")
    assert "1.953 nm along X" in warning
    assert "3.906 nm along Y" in warning
    assert "square_pixels=True" in warning


@pytest.mark.parametrize(
    ("relative_path", "channel"),
    [
        ("sample_0.h5-jpk", "height_trace"),
        ("aris_sample_0.aris", "HeightTrace"),
        ("asd_sample_0.asd", "TP"),
        ("jpk_folder_0", "height_trace"),
    ],
)
def test_square_pixel_samples_record_y_and_do_not_warn(
    resource_path, relative_path, channel, caplog
):
    """Square-pixel samples record a Y size equal to X and give no warning."""
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(resource_path / relative_path, channel=channel)
    for metadata in stack.frame_metadata:
        assert metadata["frame_pixel_size_y_nm"] == pytest.approx(
            metadata["frame_pixel_size_nm"]
        )
    assert not _warnings(caplog, "pixels are not square")


@pytest.mark.parametrize(
    ("header", "n_lines", "expected"),
    [
        # Aspect Ratio 1:1: the area is square whatever the pixel counts.
        ({"Scan Size": "1 1 ~m", "Aspect Ratio": "1:1"}, 256, 1000 / 256),
        ({"Scan Size": "1000 nm", "Aspect Ratio": "1:1"}, 256, 1000 / 256),
        # Aspect Ratio 2:1 (a 10 x 5 µm scan). NanoScope may repeat the fast
        # length as the second Scan Size value; it must not be used then.
        ({"Scan Size": "10 10 ~m", "Aspect Ratio": "2:1"}, 128, 5000 / 128),
        ({"Scan Size": "10 5 ~m", "Aspect Ratio": "2:1"}, 128, 5000 / 128),
        ({"Scan Size": "10 ~m", "Aspect Ratio": "2:1"}, 128, 5000 / 128),
        ({"Scan Size": "500 nm", "Aspect Ratio": "2:1"}, 128, 250 / 128),
        # Deliberately non-square pixels at 2:1 (64 lines over 5 µm).
        ({"Scan Size": "10 10 ~m", "Aspect Ratio": "2:1"}, 64, 5000 / 64),
        # Slow Axis Size, where present, wins.
        (
            {"Scan Size": "10 10 ~m", "Aspect Ratio": "2:1", "Slow Axis Size": "4 ~m"},
            128,
            4000 / 128,
        ),
        # No Aspect Ratio: the second Scan Size value is all there is.
        ({"Scan Size": "500 250 nm"}, 128, 250 / 128),
        ({"Scan Size": "1 0.5 \u00b5m"}, 100, 5.0),
        # Capture Now (from open files, Dec 2026): NanoScope rewrites the image
        # section's Aspect Ratio for the lines kept, here 2 lines of 512 samples
        # out of 512 set, so the lines are still 1000 nm / 512 apart.
        (
            {
                "Scan Size": "1 1 ~m",
                "Aspect Ratio": "256:1",
                "Lines": "512",
                "Number of lines": "2",
            },
            2,
            1000 / 512,
        ),
        # Another channel of the same file stored 1 line (512:1); the image
        # section's own line count is used, so it gives the same size.
        (
            {
                "Scan Size": "1 1 ~m",
                "Aspect Ratio": "256:1",
                "Lines": "512",
                "Number of lines": "2",
            },
            1,
            1000 / 512,
        ),
        # A bare-number Aspect Ratio is log2(fast/slow): 92 of 512 lines kept.
        (
            {
                "Scan Size": "332.031 332.031 nm",
                "Aspect Ratio": "2.47644",
                "Lines": "512",
                "Number of lines": "92",
            },
            92,
            332.031 / 512,
        ),
        ({"Scan Size": "10 10 ~m", "Aspect Ratio": "1"}, 128, 5000 / 128),
        # Slow Axis Size is for the whole scan, so it is divided by the lines set.
        (
            {
                "Scan Size": "1 1 ~m",
                "Slow Axis Size": "1000 nm",
                "Lines": "512",
                "Number of lines": "2",
            },
            2,
            1000 / 512,
        ),
        # Cannot be worked out: None (treated as square, as before).
        ({"Scan Size": "500 nm"}, 128, None),  # one length, no aspect ratio
        ({"Scan Size": "0 0 ~m", "Aspect Ratio": "1:1"}, 120, None),  # zero size
        ({"Scan Size": "10 10 ~m", "Aspect Ratio": "wide"}, 128, None),
        ({"Scan Size": "1 1 furlong", "Aspect Ratio": "1:1"}, 256, None),
        ({}, 256, None),
        ({"Scan Size": "1 1 ~m"}, 0, None),
    ],
)
def test_spm_slow_axis_pixel_size(header, n_lines, expected):
    """Test that .spm Y size comes from Slow Axis Size, Scan Size and Aspect Ratio."""
    result = _slow_axis_pixel_size(header, n_lines)
    if expected is None:
        assert result is None
    else:
        # rel 1e-5: bare-number aspect ratios are written to 6 significant figures.
        assert result == pytest.approx(expected, rel=1e-5)


def test_h5jpk_slow_axis_pixel_size():
    """Test that .h5-jpk Y size is the grid's slow length over its number of lines."""
    group = SimpleNamespace(
        attrs={
            "position-pattern.grid.vlength": 3e-7,
            "position-pattern.grid.jlength": 128,
        }
    )
    assert _jpk_slow_axis_pixel_size_h5(group) == pytest.approx(300 / 128)
    assert _jpk_slow_axis_pixel_size_h5(SimpleNamespace(attrs={})) is None


def test_h5jpk_flipped_axes_give_positive_sizes():
    """A negative grid length marks a flipped axis; the size is its magnitude."""
    group = SimpleNamespace(
        attrs={
            "position-pattern.grid.ulength": -1.5e-7,
            "position-pattern.grid.ilength": 128,
            "position-pattern.grid.vlength": -1.5e-7,
            "position-pattern.grid.jlength": 128,
        }
    )
    assert _jpk_pixel_to_nm_scaling_h5(group) == pytest.approx(150 / 128)
    assert _jpk_slow_axis_pixel_size_h5(group) == pytest.approx(150 / 128)


@pytest.mark.parametrize(
    ("vlength", "jlength", "expected"),
    [(3e-7, 128, 300 / 128), (-3e-7, 128, 300 / 128), (3e-7, 0, None)],
)
def test_jpk_folder_slow_axis_pixel_size(tmp_path, vlength, jlength, expected):
    """Test that JPK TIFF Y size uses the length's magnitude; zero lines gives None."""
    path = tmp_path / "frame.jpk"
    tifffile.imwrite(
        path,
        np.zeros((4, 4), dtype=np.float32),
        extratags=[(32835, "d", 1, vlength, False), (32839, "I", 1, jlength, False)],
    )
    result = _jpk_folder_slow_axis_pixel_size(path)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_jpk_folder_slow_axis_pixel_size_without_tags(tmp_path):
    """Test that a JPK TIFF without the grid tags has an unknown Y size."""
    path = tmp_path / "frame.jpk"
    tifffile.imwrite(path, np.zeros((4, 4), dtype=np.float32))
    assert _jpk_folder_slow_axis_pixel_size(path) is None


def test_asd_non_square_pixels_warn(resource_path, monkeypatch, caplog):
    """Test that an .asd header with y_nm / y_pixels different from X gives Y size."""
    from AFMReader.asd import load_asd

    from playnano.io.formats import _afmreader, read_asd

    image, pixel_size, metadata = _afmreader.unpack_afmreader_result(
        load_asd(resource_path / "asd_sample_0.asd", "TP")
    )
    metadata = dict(metadata, y_nm=200)  # 100 x 200 nm over 200 x 200 pixels
    monkeypatch.setattr(
        read_asd, "load_asd", lambda path, channel: (image, pixel_size, metadata)
    )
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(resource_path / "asd_sample_0.asd", channel="TP")
    assert stack.frame_metadata[0]["frame_pixel_size_nm"] == pytest.approx(0.5)
    assert stack.frame_metadata[0]["frame_pixel_size_y_nm"] == pytest.approx(1.0)
    assert _warnings(caplog, "pixels are not square")


def _write_aris(path, frame_overrides):
    """Write the parts of an .aris file that the Y pixel size needs."""
    with h5py.File(path, "w") as file:
        scan = file.create_group("/DataSetInfo/Global/Parameters/Scan")
        scan.attrs["FastScanSize"] = 2e-6
        scan.attrs["SlowScanSize"] = 1e-6
        data = file.create_group("/DataSet/Resolution 0")
        for frame_index, overrides in enumerate(frame_overrides):
            data.create_group(f"Frame {frame_index}")
            if overrides:
                frame_scan = file.create_group(
                    f"/DataSetInfo/Frames/Frame {frame_index}/Parameters/Scan"
                )
                for name, value in overrides.items():
                    frame_scan.attrs[name] = value


def test_aris_slow_axis_pixel_sizes_follow_frame_changes(tmp_path):
    """Test that ARIS Y sizes follow scan changes; missing SlowScanSize keeps ratio."""
    path = tmp_path / "scan.aris"
    _write_aris(
        path,
        [
            {},
            {"FastScanSize": 4e-7, "SlowScanSize": 3e-7},
            {"FastScanSize": 4e-7},  # slow size not recorded: keep the 2:1 ratio
        ],
    )
    with h5py.File(path, "r") as file:
        sizes = load_slow_axis_pixel_sizes(
            file["/DataSet/Resolution 0"], file["/DataSetInfo"], n_lines=100
        )
    assert sizes == pytest.approx([10.0, 3.0, 2.0])


# --- Resampling -------------------------------------------------------------


def _spm_copy_with_header(source_folder, tmp_path, replacements):
    """Copy the .spm sample folder, replacing header text with text of equal length."""
    folder = tmp_path / "spm"
    folder.mkdir()
    for source in sorted(source_folder.iterdir()):
        content = source.read_bytes()
        for old, new in replacements:
            assert len(old) == len(new)
            content = content.replace(old, new)
        (folder / source.name).write_bytes(content)
    return folder


def test_spm_rectangular_scan_with_square_pixels_is_not_flagged(
    resource_path, tmp_path, caplog
):
    """
    Aspect Ratio 2:1 with Scan Size "1 1 ~m": a 1 µm x 0.5 µm scan at 512 x 256.

    The second Scan Size value repeats the fast length, so the pixels are square
    (1.953 nm). Reading it as the slow length would wrongly report 3.9 nm.
    """
    folder = _spm_copy_with_header(
        resource_path / "spm_folder_0",
        tmp_path,
        [(b"Aspect Ratio: 1:1", b"Aspect Ratio: 2:1")],
    )
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(folder, channel="Height")
    assert stack.frame_metadata[0]["frame_pixel_size_y_nm"] == pytest.approx(1000 / 512)
    assert not _warnings(caplog, "pixels are not square")
    resampled = load_afm_stack(folder, channel="Height", square_pixels=True)
    assert resampled.data.shape == (4, 256, 512)
    assert "resampled_to_square_pixels" not in resampled.acquisition


def test_spm_lines_set_alone_does_not_change_y(resource_path, tmp_path, caplog):
    """
    The image section (256 lines over a 1:1 area) decides Y, not ``Lines``.

    Changing the scan section's ``Lines`` to 512 leaves Y at 1000 nm / 256.
    """
    folder = _spm_copy_with_header(
        resource_path / "spm_folder_0", tmp_path, [(b"\\Lines: 256", b"\\Lines: 512")]
    )
    stack = load_afm_stack(folder, channel="Height")
    assert stack.frame_metadata[0]["frame_pixel_size_y_nm"] == pytest.approx(1000 / 256)


def test_spm_header_sections_are_paired(tmp_path):
    """
    Scan section first, then image sections: the last image section's values win.

    Header excerpt from a Capture Now file (03181240.0_00002.spm, Pyne et al.,
    figshare 13116890, CC BY 4.0) whose channels stored 1 and 2 lines.
    """
    header_text = "\r\n".join(
        [
            "\\*Ciao scan list",
            "\\Scan Size: 1000 nm",
            "\\Samps/line: 512",
            "\\Lines: 512",
            "\\Aspect Ratio: 1:1",
            "\\*Ciao image list",
            "\\Samps/line: 512",
            "\\Number of lines: 1",
            "\\Aspect Ratio: 512:1",
            "\\Scan Size: 1 1 ~m",
            "\\*Ciao image list",
            "\\Samps/line: 512",
            "\\Number of lines: 2",
            "\\Aspect Ratio: 256:1",
            "\\Scan Size: 1 1 ~m",
            "\\*File list end",
        ]
    )
    path = tmp_path / "capture_now.spm"
    path.write_bytes(header_text.encode("latin1"))
    header = parse_spm_header(path)
    for rows in (1, 2):
        assert _slow_axis_pixel_size(header, rows) == pytest.approx(1000 / 512)


def test_square_pixels_resamples_spm_sample(resource_path):
    """square_pixels=True resamples the .spm sample to 512 x 512 and records it."""
    stack = load_afm_stack(
        resource_path / "spm_folder_0", channel="Height", square_pixels=True
    )
    assert stack.data.shape == (4, 512, 512)
    assert stack.pixel_size_nm == pytest.approx(1000 / 512)
    for pixel_size_x, pixel_size_y in frame_pixel_sizes(stack):
        assert pixel_size_x == pytest.approx(1000 / 512)
        assert pixel_size_y == pytest.approx(1000 / 512)
    record = stack.acquisition["resampled_to_square_pixels"]
    assert record["original_shape"] == [256, 512]
    assert record["shape"] == [512, 512]
    assert record["frames"] == [0, 1, 2, 3]
    assert record["method"].startswith("linear")
    (run,) = record["runs"]
    assert run["frames"] == [0, 3]
    assert run["original_pixel_size_nm"] == pytest.approx(
        {"x": 1000 / 512, "y": 1000 / 256}
    )
    assert run["target_pixel_size_nm"] == pytest.approx(1000 / 512)
    assert run["pixel_size_nm"] == pytest.approx({"x": 1000 / 512, "y": 1000 / 512})
    assert record["resampled_axis"] == "y"
    assert record["playnano_version"]
    assert "calibration" in record["note"]


def test_square_pixels_leaves_square_files_unchanged(resource_path):
    """square_pixels=True leaves a file with square pixels unchanged."""
    path = resource_path / "sample_0.h5-jpk"
    plain = load_afm_stack(path)
    resampled = load_afm_stack(path, square_pixels=True)
    np.testing.assert_array_equal(plain.data, resampled.data)
    assert "resampled_to_square_pixels" not in resampled.acquisition


def test_resampling_keeps_a_linear_ramp_linear():
    """Height = distance along Y stays so at the new pixel centres."""
    rows = np.arange(10)
    frame = np.repeat(((rows + 0.5) * 4.0)[:, None], 6, axis=1)  # 4 nm rows
    stack = _stack(frame[None].copy(), pixel_size_x=2.0, pixel_size_y=4.0)
    resample_to_square_pixels(stack)
    assert stack.data.shape == (1, 20, 6)
    new_centres = (np.arange(20) + 0.5) * 2.0
    # Interior rows are interpolated exactly; the edge rows take the nearest value.
    np.testing.assert_allclose(stack.data[0, 1:-1, 0], new_centres[1:-1])
    assert stack.data.min() >= frame.min() and stack.data.max() <= frame.max()


@pytest.mark.parametrize(("axis", "new_length"), [(0, 74), (0, 51), (1, 61)])
def test_resampling_matches_scipy_linear_zoom(axis, new_length):
    """Without NaNs, the interpolation equals scipy's linear zoom in grid mode."""
    from scipy import ndimage

    frame = np.random.default_rng(0).normal(size=(37, 23))
    factors = [1.0, 1.0]
    factors[axis] = new_length / frame.shape[axis]
    expected = ndimage.zoom(frame, factors, order=1, mode="nearest", grid_mode=True)
    np.testing.assert_allclose(
        _resample_axis(frame, axis, new_length), expected, atol=1e-12
    )


def test_resampling_x_when_x_pixels_are_larger():
    """When X pixels are larger, X is resampled to the Y size."""
    stack = _stack(np.ones((2, 8, 5)), pixel_size_x=3.0, pixel_size_y=1.0)
    resample_to_square_pixels(stack)
    assert stack.data.shape == (2, 8, 15)
    assert frame_pixel_sizes(stack) == [(1.0, 1.0), (1.0, 1.0)]
    assert stack.pixel_size_nm == 1.0


def test_resampling_does_not_spread_nan_beyond_neighbours():
    """A NaN affects only the new pixels interpolated from it."""
    frame = np.zeros((10, 10))
    frame[5, 5] = np.nan
    stack = _stack(frame[None].copy(), pixel_size_x=1.0, pixel_size_y=2.0)
    resample_to_square_pixels(stack)
    nan_rows, nan_cols = np.nonzero(np.isnan(stack.data[0]))
    assert set(nan_cols) == {5}
    assert set(nan_rows) <= {9, 10, 11, 12}
    assert np.isfinite(stack.data).sum() == stack.data.size - len(nan_rows)


def test_resampling_integer_data_gives_floats():
    """Resampling integer data gives floating-point data."""
    stack = _stack(np.ones((1, 4, 4), dtype=np.int16), 1.0, 2.0)
    resample_to_square_pixels(stack)
    assert np.issubdtype(stack.data.dtype, np.floating)
    assert stack.data.shape == (1, 8, 4)


def test_resampling_refuses_processed_stacks():
    """Resampling a stack with processed data raises ValueError."""
    stack = _stack(np.zeros((1, 4, 4)), 1.0, 2.0)
    stack.processed["raw"] = stack.data.copy()
    with pytest.raises(ValueError, match="original instrument file"):
        resample_to_square_pixels(stack)


def test_resampling_refuses_frames_that_would_differ_in_shape():
    """Resampling raises if the resampled frames would differ in shape."""
    stack = _stack(np.zeros((2, 4, 4)), 1.0, 2.0)
    stack.frame_metadata[1]["frame_pixel_size_y_nm"] = 1.0  # square
    with pytest.raises(ValueError, match="different shapes"):
        resample_to_square_pixels(stack)


def test_check_pixel_sizes_without_y_sizes_does_nothing(caplog):
    """A stack with no Y sizes is left alone, with no warning."""
    stack = AFMImageStack(np.zeros((2, 4, 4)), 1.0, "height_trace", "plain.npz")
    with caplog.at_level(logging.WARNING):
        assert check_pixel_sizes(stack, square_pixels=True) is stack
    assert stack.data.shape == (2, 4, 4)
    assert not caplog.records


def test_check_pixel_sizes_names_only_the_non_square_frames(caplog):
    """The non-square warning names only the frames with non-square pixels."""
    stack = _stack(np.zeros((4, 4, 4)), 1.0, 1.0)
    for frame_index in (1, 2):
        stack.frame_metadata[frame_index]["frame_pixel_size_y_nm"] = 2.0
    with caplog.at_level(logging.WARNING):
        check_pixel_sizes(stack)
    (warning,) = _warnings(caplog, "pixels are not square")
    assert "frames 1–2" in warning


def test_small_differences_count_as_square(caplog):
    """X and Y sizes within 1% count as square: no warning, no resampling."""
    stack = _stack(np.zeros((1, 4, 4)), 1.0, 1.005)
    with caplog.at_level(logging.WARNING):
        check_pixel_sizes(stack, square_pixels=True)
    assert stack.data.shape == (1, 4, 4)
    assert not _warnings(caplog, "pixels are not square")


@pytest.mark.parametrize(
    ("save", "load"),
    [(save_npz_bundle, load_npz_bundle), (save_h5_bundle, load_h5_bundle)],
    ids=["npz", "h5"],
)
def test_resampling_record_survives_a_bundle(resource_path, tmp_path, save, load):
    """The resampling record and Y sizes survive saving and loading a bundle."""
    stack = load_afm_stack(
        resource_path / "spm_folder_0", channel="Height", square_pixels=True
    )
    path = tmp_path / "resampled"
    save(path, stack)
    saved_file = next(tmp_path.glob("resampled*"))
    reloaded = load(saved_file)
    assert reloaded.data.shape == (4, 512, 512)
    record = reloaded.acquisition["resampled_to_square_pixels"]
    assert record["original_shape"] == [256, 512]
    assert reloaded.frame_metadata[0]["frame_pixel_size_y_nm"] == pytest.approx(
        1000 / 512
    )


def test_square_pixels_refused_for_a_processed_bundle(resource_path, tmp_path):
    """square_pixels=True on a bundle with processed data raises ValueError."""
    stack = load_afm_stack(resource_path / "spm_folder_0", channel="Height")
    stack.processed["raw"] = stack.data.copy()
    save_npz_bundle(tmp_path / "processed", stack)
    saved_file = next(tmp_path.glob("processed*"))
    with pytest.raises(ValueError, match="original instrument file"):
        load_afm_stack(saved_file, square_pixels=True)


def test_load_data_passes_square_pixels(resource_path):
    """AFMImageStack.load_data passes square_pixels on to the loader."""
    stack = AFMImageStack.load_data(
        resource_path / "spm_folder_0", channel="Height", square_pixels=True
    )
    assert stack.data.shape == (4, 512, 512)


@pytest.mark.parametrize(
    ("command", "target"),
    [
        (["process"], "playnano.cli.handlers.process_pipeline_mode"),
        (
            ["analyze", "--analysis-steps", "feature_detection"],
            "playnano.cli.handlers.analyze_pipeline_mode",
        ),
        (["play"], "playnano.cli.handlers.play_pipeline_mode"),
    ],
)
@pytest.mark.parametrize("flag", [True, False])
def test_square_pixels_flag_reaches_the_command(monkeypatch, command, target, flag):
    """--square-pixels reaches the process, analyze and play modes."""
    argv = ["playnano", command[0], "input.spm", *command[1:]]
    argv += ["--square-pixels"] if flag else []
    monkeypatch.setattr(sys, "argv", argv)
    with patch(target) as mode:
        main()
    assert mode.call_args.kwargs["square_pixels"] is flag


def test_square_pixels_flag_reaches_the_wizard(monkeypatch):
    """--square-pixels reaches the wizard."""
    monkeypatch.setattr(
        sys, "argv", ["playnano", "wizard", "input.spm", "--square-pixels"]
    )
    with patch("playnano.cli.handlers.Wizard") as wizard:
        main()
    assert wizard.call_args.kwargs["square_pixels"] is True


# --- Pixel size changing during a recording --------------------------------


def _stack_with_sizes(pixel_sizes):
    return AFMImageStack(
        np.zeros((len(pixel_sizes), 4, 4)),
        pixel_size_nm=pixel_sizes[0],
        channel="HeightTrace",
        file_path="zoom.aris",
        frame_metadata=[{"frame_pixel_size_nm": size} for size in pixel_sizes],
    )


def test_pixel_size_change_warns_and_finds_runs(caplog):
    """A pixel size change is warned about, with runs and the step to keep one."""
    with caplog.at_level(logging.WARNING):
        stack = _stack_with_sizes([7.8125] * 3 + [1.171875] * 2)
    assert "pixel_size_runs" not in stack.acquisition
    assert stack._find_pixel_size_runs() == [
        {"frames": [0, 2], "pixel_size_nm": 7.8125},
        {"frames": [3, 4], "pixel_size_nm": 1.171875},
    ]
    (warning,) = _warnings(caplog, "pixel size changes")
    assert "frames 0–2: 7.812 nm, frames 3–4: 1.172 nm" in warning
    assert '"select_frame_range:start=0,end=3"' in warning
    assert "longest run (frames 0\u20132)" in warning and "stack[0:3]" in warning
    assert "recorded in the provenance" in warning


def test_one_pixel_size_does_not_warn(caplog):
    """Frames whose sizes differ only by rounding are one run: no warning."""
    with caplog.at_level(logging.WARNING):
        stack = _stack_with_sizes([2.0, 2.0, 2.0 * (1 + 1e-9)])
    assert len(stack._find_pixel_size_runs()) == 1
    assert not _warnings(caplog, "pixel size changes")


def test_slice_of_one_run_does_not_warn(caplog):
    """Slicing out frames of one pixel size gives no warning."""
    stack = _stack_with_sizes([5.0, 5.0, 1.0, 1.0])
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        part = stack[2:]
    assert len(part._find_pixel_size_runs()) == 1
    assert not _warnings(caplog, "pixel size changes")


def test_single_frame_runs_are_named_as_frames(caplog):
    """A run of one frame is named 'frame N', not 'frames N–N'."""
    with caplog.at_level(logging.WARNING):
        _stack_with_sizes([1.0, 2.0, 2.0])
    (warning,) = _warnings(caplog, "pixel size changes")
    assert "frame 0: 1 nm, frames 1–2: 2 nm" in warning


# --- Media export scale bar -------------------------------------------------


def test_media_export_uses_each_frames_pixel_size():
    """Particle media export uses each frame's own pixel size."""
    stack = _stack_with_sizes([5.0, 5.0, 1.0, 1.0])
    track = {"frames": [1, 2, 3]}
    assert _track_pixel_sizes(stack, track, 3, default_nm=5.0) == [5.0, 1.0, 1.0]


def test_media_export_falls_back_to_the_stack_pixel_size():
    """Media export uses the default size when the track's frames are unusable."""
    stack = _stack_with_sizes([5.0, 1.0])
    assert _track_pixel_sizes(stack, {}, 2, default_nm=5.0) == [5.0, 5.0]
    assert _track_pixel_sizes(stack, {"frames": [0]}, 2, default_nm=5.0) == [
        5.0,
        5.0,
    ]
    assert _track_pixel_sizes(stack, {"frames": [0, 9]}, 2, default_nm=5.0) == [
        5.0,
        5.0,
    ]


def test_non_square_bundle_saved_without_resampling_warns_again(
    resource_path, tmp_path, caplog
):
    """A non-square stack saved as a bundle warns again when reloaded."""
    stack = load_afm_stack(resource_path / "spm_folder_0", channel="Height")
    save_npz_bundle(tmp_path / "plain", stack)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        reloaded = load_afm_stack(next(tmp_path.glob("plain*")))
    assert reloaded.data.shape == (4, 256, 512)
    assert _warnings(caplog, "pixels are not square")


def test_non_square_frames_with_gaps_are_named(caplog):
    """Non-square frames with gaps are named as single frames and ranges."""
    stack = _stack(np.zeros((6, 4, 4)), 1.0, 1.0)
    for frame_index in (0, 3, 4, 5):
        stack.frame_metadata[frame_index]["frame_pixel_size_y_nm"] = 2.0
    with caplog.at_level(logging.WARNING):
        check_pixel_sizes(stack)
    (warning,) = _warnings(caplog, "pixels are not square")
    assert "frames 0, 3\u20135" in warning


def test_unknown_x_size_falls_back_to_the_stack_size(caplog):
    """A frame whose frame_pixel_size_nm is None uses the stack's pixel size."""
    stack = AFMImageStack(
        np.zeros((1, 4, 4)),
        1.0,
        "height_trace",
        "partial.npz",
        frame_metadata=[{"frame_pixel_size_nm": None, "frame_pixel_size_y_nm": 2.0}],
    )
    assert frame_pixel_sizes(stack) == [(1.0, 2.0)]
    with caplog.at_level(logging.WARNING):
        check_pixel_sizes(stack)
    assert _warnings(caplog, "pixels are not square")


def test_pixel_size_change_in_y_only_is_a_new_run(caplog):
    """A change in the Y size alone starts a new run."""
    with caplog.at_level(logging.WARNING):
        stack = AFMImageStack(
            np.zeros((4, 4, 4)),
            2.0,
            "height_trace",
            "lines.spm",
            frame_metadata=[
                {"frame_pixel_size_nm": 2.0, "frame_pixel_size_y_nm": size}
                for size in (2.0, 2.0, 4.0, 4.0)
            ],
        )
    assert stack._find_pixel_size_runs() == [
        {"frames": [0, 1], "pixel_size_nm": 2.0},
        {"frames": [2, 3], "pixel_size_nm": 2.0, "pixel_size_y_nm": 4.0},
    ]
    (warning,) = _warnings(caplog, "pixel size changes")
    assert "frames 2\u20133: 2 \u00d7 4 nm" in warning


def test_resampling_keeps_runs_in_step_without_a_second_warning(caplog):
    """The runs come from the frame metadata, so they follow the resampled sizes."""
    stack = AFMImageStack(
        np.zeros((2, 4, 4)),
        2.0,
        "height_trace",
        "zoom.aris",
        frame_metadata=[
            {"frame_pixel_size_nm": 2.0, "frame_pixel_size_y_nm": 1.0},
            {"frame_pixel_size_nm": 4.0, "frame_pixel_size_y_nm": 2.0},
        ],
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        resample_to_square_pixels(stack)
    assert stack.data.shape == (2, 4, 8)
    assert stack._find_pixel_size_runs() == [
        {"frames": [0, 0], "pixel_size_nm": 1.0},
        {"frames": [1, 1], "pixel_size_nm": 2.0},
    ]
    assert not _warnings(caplog, "pixel size changes")


# --- The warning's step, pixel_size_nm after frame edits, and one
#  resampling record per run of pixel size -----------------------


def _run_steps(stack, processing_string):
    """Run a --processing string on a stack, as the CLI does."""
    pipeline = ProcessingPipeline(stack)
    for step_name, parameters in parse_processing_string(processing_string):
        pipeline.add_filter(step_name, **parameters)
    pipeline.run()
    return stack


def test_pixel_size_warning_step_keeps_the_longest_run(caplog):
    """The step in the warning, pasted as it is, leaves frames of one pixel size."""
    with caplog.at_level(logging.WARNING):
        stack = _stack_with_sizes([7.8125] * 2 + [3.125] * 2 + [1.171875] * 4 + [2.0])
    (warning,) = _warnings(caplog, "pixel size changes")
    assert "longest run (frames 4\u20137)" in warning
    assert "stack[4:8]" in warning
    processing_string = warning.split('processing step: "')[1].split('"')[0]
    assert processing_string == "select_frame_range:start=4,end=8"

    _run_steps(stack, processing_string)
    assert stack.data.shape[0] == 4
    assert {metadata["frame_pixel_size_nm"] for metadata in stack.frame_metadata} == {
        1.171875
    }
    assert stack.pixel_size_nm == pytest.approx(1.171875)


def test_pixel_size_warning_names_a_single_frame_run(caplog):
    """The warning names a longest run of one frame and gives its step."""
    with caplog.at_level(logging.WARNING):
        _stack_with_sizes([7.8125, 1.171875])
    (warning,) = _warnings(caplog, "pixel size changes")
    assert "longest run (frame 0)" in warning
    assert '"select_frame_range:start=0,end=1"' in warning


def test_slice_takes_its_first_frames_pixel_size():
    """A slice's pixel_size_nm is its first frame's."""
    stack = _stack_with_sizes([7.8125] * 2 + [1.171875] * 3)
    assert stack[2:].pixel_size_nm == pytest.approx(1.171875)
    assert stack[:2].pixel_size_nm == pytest.approx(7.8125)


def test_slice_without_frame_sizes_keeps_the_stack_pixel_size():
    """A slice keeps the stack's pixel_size_nm when frames record no size."""
    stack = AFMImageStack(np.zeros((3, 4, 4)), 2.0, "height_trace", "plain.npz")
    assert stack[1:].pixel_size_nm == 2.0


def test_stack_edit_updates_pixel_size_and_a_rerun_restores_it(caplog):
    """A frame edit updates pixel_size_nm, and a rerun from raw restores it."""
    stack = _stack_with_sizes([7.8125] * 2 + [1.171875] * 3)
    pipeline = ProcessingPipeline(stack).add_filter(
        "select_frame_range", start=2, end=5
    )
    pipeline.run()
    assert stack.pixel_size_nm == pytest.approx(1.171875)
    assert stack.state_backups["pixel_size_nm_before_edit"] == pytest.approx(7.8125)

    # A new run starts from the raw frames, so the original size comes back.
    ProcessingPipeline(stack).add_filter("remove_plane").run()
    assert stack.data.shape[0] == 5
    assert stack.pixel_size_nm == pytest.approx(7.8125)


def test_restore_frame_metadata_restores_the_pixel_size():
    """restore_frame_metadata also restores pixel_size_nm."""
    stack = _stack_with_sizes([7.8125] * 2 + [1.171875] * 3)
    ProcessingPipeline(stack).add_filter("drop_frame_range", start=0, end=2).run()
    stack.restore_frame_metadata()
    assert len(stack.frame_metadata) == 5
    assert stack.pixel_size_nm == pytest.approx(7.8125)
    assert "pixel_size_nm_before_edit" not in stack.state_backups


def test_ome_tiff_export_after_keeping_one_pixel_size(tmp_path):
    """OME-TIFF export refused this before: pixel_size_nm was the dropped frames'."""
    stack = _stack_with_sizes([7.8125] * 2 + [1.171875] * 3)
    ProcessingPipeline(stack).add_filter("select_frame_range", start=2, end=5).run()
    path = tmp_path / "kept.ome.tif"
    save_ome_tiff_stack(path, stack)
    reloaded = load_ome_tiff_stack(path)
    assert reloaded.data.shape[0] == 3
    assert reloaded.pixel_size_nm == pytest.approx(1.171875, rel=1e-4)


@pytest.mark.parametrize(
    ("save", "load"),
    [(save_npz_bundle, load_npz_bundle), (save_h5_bundle, load_h5_bundle)],
)
def test_raw_bundle_keeps_the_raw_first_frames_pixel_size(tmp_path, save, load):
    """Raw bundles save the raw first frame's size; others the kept frames'."""
    stack = _stack_with_sizes([7.8125] * 2 + [1.171875] * 3)
    ProcessingPipeline(stack).add_filter("select_frame_range", start=2, end=5).run()
    save(tmp_path / "raw", stack, raw=True)
    raw_reloaded = load(next(tmp_path.glob("raw*")))
    assert raw_reloaded.data.shape[0] == 5
    assert raw_reloaded.pixel_size_nm == pytest.approx(7.8125)
    save(tmp_path / "kept", stack)
    kept_reloaded = load(next(tmp_path.glob("kept*")))
    assert kept_reloaded.pixel_size_nm == pytest.approx(1.171875)


def test_resampling_record_has_one_entry_per_run_of_pixel_size():
    """Frames resampled at different pixel sizes each get their own record entry."""
    stack = AFMImageStack(
        np.zeros((5, 4, 4)),
        2.0,
        "height_trace",
        "zoom.aris",
        frame_metadata=[{"frame_pixel_size_nm": 2.0, "frame_pixel_size_y_nm": 4.0}] * 2
        + [{"frame_pixel_size_nm": 1.0, "frame_pixel_size_y_nm": 2.0}] * 3,
    )
    # Each frame needs its own metadata dict, as a reader would give.
    stack.frame_metadata = [dict(metadata) for metadata in stack.frame_metadata]
    resample_to_square_pixels(stack)
    record = stack.acquisition["resampled_to_square_pixels"]
    assert record["frames"] == [0, 1, 2, 3, 4]
    assert [run["frames"] for run in record["runs"]] == [[0, 1], [2, 4]]
    assert record["runs"][0]["original_pixel_size_nm"] == {"x": 2.0, "y": 4.0}
    assert record["runs"][0]["target_pixel_size_nm"] == 2.0
    assert record["runs"][1]["original_pixel_size_nm"] == {"x": 1.0, "y": 2.0}
    assert record["runs"][1]["pixel_size_nm"] == pytest.approx({"x": 1.0, "y": 1.0})


# --- OME-TIFF keeps the Y pixel size ----------------------------------------


def _non_square_stack():
    """Return a 1 µm square scanned with 512 samples per line and 256 lines."""
    return AFMImageStack(
        np.zeros((2, 256, 512)),
        1000 / 512,
        "height_trace",
        "scan.spm",
        frame_metadata=[
            {"frame_pixel_size_nm": 1000 / 512, "frame_pixel_size_y_nm": 1000 / 256}
            for _ in range(2)
        ],
    )


def test_ome_tiff_saves_and_reloads_the_y_pixel_size(tmp_path, caplog):
    """OME-TIFF saves the Y pixel size and reads it back on loading."""
    path = tmp_path / "scan.ome.tif"
    save_ome_tiff_stack(path, _non_square_stack())
    with tifffile.TiffFile(path) as tif:
        # OME sizes are in µm.
        assert 'PhysicalSizeX="0.001953125"' in tif.ome_metadata
        assert 'PhysicalSizeY="0.00390625"' in tif.ome_metadata
        tags = tif.pages[0].tags
        x_resolution = tags["XResolution"].value
        y_resolution = tags["YResolution"].value
    # Pixels per inch: twice as many along X as along Y.
    assert x_resolution[0] / x_resolution[1] == pytest.approx(
        2 * y_resolution[0] / y_resolution[1], rel=1e-6
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        reloaded = load_afm_stack(path)
    assert reloaded.frame_metadata[0]["frame_pixel_size_nm"] == pytest.approx(
        1000 / 512
    )
    assert reloaded.frame_metadata[0]["frame_pixel_size_y_nm"] == pytest.approx(
        1000 / 256
    )
    assert _warnings(caplog, "not square")


def test_ome_tiff_without_y_sizes_writes_the_x_size_for_both(tmp_path):
    """OME-TIFF uses the X size for Y when frames record no Y size."""
    stack = AFMImageStack(np.zeros((2, 4, 4)), 2.0, "height_trace", "plain.npz")
    path = tmp_path / "plain.ome.tif"
    save_ome_tiff_stack(path, stack)
    with tifffile.TiffFile(path) as tif:
        assert 'PhysicalSizeX="0.002"' in tif.ome_metadata
        assert 'PhysicalSizeY="0.002"' in tif.ome_metadata
    reloaded = load_ome_tiff_stack(path)
    assert reloaded.frame_metadata[0]["frame_pixel_size_y_nm"] == pytest.approx(2.0)


def test_ome_tiff_refuses_a_y_size_that_changes_between_frames(tmp_path):
    """OME-TIFF export raises if the Y size differs between frames."""
    stack = _non_square_stack()
    stack.frame_metadata[1]["frame_pixel_size_y_nm"] = 1000 / 128
    with pytest.raises(ValueError, match="Y pixel size is not consistent"):
        save_ome_tiff_stack(tmp_path / "mixed.ome.tif", stack)


# --- End to end: load, process, export and reload ----------------------------


@pytest.mark.parametrize("square_pixels", [True, False], ids=["resampled", "original"])
def test_spm_processed_exported_and_reloaded(
    resource_path, tmp_path, caplog, square_pixels
):
    """Load the .spm sample, process it, save OME-TIFF and reload: sizes are kept."""
    stack = process_stack(
        resource_path / "spm_folder_0",
        channel="Height",
        steps=[("remove_plane", {})],
        square_pixels=square_pixels,
    )
    expected_shape = (4, 512, 512) if square_pixels else (4, 256, 512)
    expected_y_nm = 1000 / 512 if square_pixels else 1000 / 256
    assert stack.data.shape == expected_shape
    assert [step["name"] for step in stack.provenance["processing"]["steps"]] == [
        "remove_plane"
    ]
    assert ("resampled_to_square_pixels" in stack.acquisition) is square_pixels

    path = tmp_path / "spm.ome.tif"
    save_ome_tiff_stack(path, stack)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        reloaded = load_afm_stack(path)
    assert reloaded.data.shape == expected_shape
    np.testing.assert_allclose(reloaded.data, stack.data, rtol=1e-6)
    for pixel_size_x, pixel_size_y in frame_pixel_sizes(reloaded):
        assert pixel_size_x == pytest.approx(1000 / 512)
        assert pixel_size_y == pytest.approx(expected_y_nm)
    assert bool(_warnings(caplog, "pixels are not square")) is not square_pixels
    processing = reloaded.provenance["processing"]
    assert processing["steps_in_input_file"][0]["name"] == "remove_plane"
