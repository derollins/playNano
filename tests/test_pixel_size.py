"""Tests for non-square pixels, resampling and pixel-size changes (#155)."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import tifffile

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

# --- Reading the Y pixel size ---------------------------------------------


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
