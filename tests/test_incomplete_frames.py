"""Tests for pixels JPK marks as having no data, and the no_data_to_nan filter."""

import logging
import shutil

import h5py
import numpy as np
import pytest
import tifffile

from playnano.afm_stack import AFMImageStack
from playnano.errors import ProcessingError
from playnano.io.formats.read_jpk_folder import _unscanned_pixels
from playnano.io.loader import load_afm_stack
from playnano.processing.pipeline import ProcessingPipeline
from playnano.utils.io_utils import (
    FRAME_METADATA_KEYS,
    JPK_NO_DATA,
    build_frame_metadata,
    count_no_data,
    log_no_data_frames,
)


def _no_data_warnings(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "pixels with no data" in r.getMessage()
    ]


def _run(stack, *steps):
    pipeline = ProcessingPipeline(stack)
    for step in steps:
        name, params = step if isinstance(step, tuple) else (step, {})
        pipeline.add_filter(name, **params)
    return pipeline.run()


def test_no_data_value_is_the_largest_32_bit_integer():
    """Test that JPK's no-data value is the largest 32-bit integer."""
    assert JPK_NO_DATA == np.iinfo(np.int32).max


def test_no_data_counts_are_frame_metadata_keys():
    """Test that the no-data counts are frame metadata keys, None by default."""
    keys = {"unscanned_lines", "no_data_pixels", "no_data_value"}
    assert keys <= set(FRAME_METADATA_KEYS)
    empty = build_frame_metadata(timestamp=0.0, frame_pixel_size_nm=1.0)
    assert all(empty[key] is None for key in keys)
    counted = build_frame_metadata(
        timestamp=0.0,
        frame_pixel_size_nm=1.0,
        unscanned_lines=np.int64(3),
        no_data_pixels=np.int64(31),
        no_data_value=np.float32(-436.5),
    )
    assert counted["unscanned_lines"] == 3 and counted["no_data_pixels"] == 31
    assert counted["no_data_value"] == -436.5
    assert isinstance(counted["no_data_value"], float)


def test_count_no_data_separates_whole_lines_from_scattered_pixels():
    """Test that count_no_data counts whole lines apart from scattered pixels."""
    no_data = np.zeros((6, 10), dtype=bool)
    no_data[4:] = True  # two whole lines
    no_data[0, 3] = no_data[2, 7] = True  # two scattered pixels
    assert count_no_data(no_data) == (2, 22)
    assert count_no_data(np.zeros((6, 10), dtype=bool)) == (0, 0)


def test_log_no_data_frames(caplog):
    """Test that one warning names, counts and summarises frames with no data."""
    with caplog.at_level(logging.INFO):
        log_no_data_frames(
            "video",
            [
                (0, "a.jpk", 0, 100, 1, 10000, -436.0),  # isolated: counted
                (1, "b.jpk", 0, 100, 2, 10000, -436.0),
                (2, "c.jpk", 0, 100, 415, 10000, -436.0),  # over 1%: named
                (3, "d.jpk", 15, 100, 1500, 10000, -436.0),  # 15 whole lines
            ],
        )
        log_no_data_frames("complete", [])
    (warning,) = _no_data_warnings(caplog)
    assert warning.startswith("video: 4 frames have pixels with no data")
    assert "load as a height of -436" in warning
    assert "frame 3 (d.jpk): 15 of 100 lines not scanned" in warning
    assert "frame 2 (c.jpk): 415 of 10000 pixels" in warning
    assert "d.jpk): 1500" not in warning  # its no-data pixels are its lines
    assert "2 frames with a few isolated pixels (1 to 2 per frame)" in warning
    assert "no_data_to_nan" in warning
    assert not any("complete" in r.getMessage() for r in caplog.records)


# --- the no_data_to_nan filter -----------------------------------------------


def _stack_with_no_data():
    data = np.zeros((3, 4, 5))
    data[:] = np.arange(20.0).reshape(4, 5)
    data[2, :2] = -436.0  # 2 unscanned lines in the last frame
    data[0, 3, 4] = -436.0  # one stray pixel
    metadata = [
        build_frame_metadata(
            timestamp=float(i),
            frame_pixel_size_nm=1.0,
            unscanned_lines=lines,
            no_data_pixels=pixels,
            no_data_value=-436.0 if pixels else None,
        )
        for i, (lines, pixels) in enumerate([(0, 1), (0, 0), (2, 10)])
    ]
    return AFMImageStack(data, 1.0, "height_trace", "x.jpk", metadata)


def test_pipeline_passes_each_frame_its_metadata():
    """Test that the pipeline passes each frame its own metadata."""
    stack = _stack_with_no_data()
    out = _run(stack, "no_data_to_nan")
    assert np.isnan(out[0]).sum() == 1 and np.isnan(out[0, 3, 4])
    assert not np.isnan(out[1]).any()
    assert np.isnan(out[2, :2]).all() and not np.isnan(out[2, 2:]).any()
    # The raw data keep the file's values; the step is in the provenance.
    assert stack.processed["raw"][2, 0, 0] == -436.0
    (record,) = stack.provenance["processing"]["steps"]
    assert record["name"] == "no_data_to_nan" and record["params"] == {}


def test_no_data_to_nan_after_a_stack_edit_uses_the_kept_frames_metadata():
    """Test that after a stack edit, the kept frames' metadata is used."""
    stack = _stack_with_no_data()
    out = _run(stack, ("drop_frames", {"indices_to_drop": [0]}), "no_data_to_nan")
    assert out.shape[0] == 2
    assert not np.isnan(out[0]).any()
    assert np.isnan(out[1, :2]).all()


def test_no_data_to_nan_after_levelling_stops_the_pipeline():
    """Test that no_data_to_nan after levelling stops the pipeline."""
    stack = _stack_with_no_data()
    with pytest.raises(ProcessingError, match="put no_data_to_nan first"):
        _run(stack, "zero_mean", "no_data_to_nan")
    assert stack.data[2, 0, 0] == -436.0  # the stack is unchanged


@pytest.mark.parametrize("bundle", ["npz", "h5", "ome.tif"])
def test_no_data_to_nan_after_a_saved_and_reloaded_stack(bundle, tmp_path, caplog):
    """Test that bundles keep the no-data pixels and OME-TIFF reloads warn."""
    from playnano.io.export_data import (
        save_h5_bundle,
        save_npz_bundle,
        save_ome_tiff_stack,
    )
    from playnano.io.loader import load_afm_stack

    save = {
        "npz": save_npz_bundle,
        "h5": save_h5_bundle,
        "ome.tif": save_ome_tiff_stack,
    }[bundle]
    save(
        tmp_path / ("stack.ome.tif" if bundle == "ome.tif" else "stack"),
        _stack_with_no_data(),
    )
    reloaded = load_afm_stack(next(tmp_path.glob("stack*")))
    with caplog.at_level(logging.WARNING):
        out = _run(reloaded, "no_data_to_nan")
    warned = any("reads 'no_data_value'" in m for m in caplog.messages)
    if bundle == "ome.tif":
        assert warned and not np.isnan(out).any()
    else:
        assert not warned and np.isnan(out[2, :2]).all()


# --- JPK folder --------------------------------------------------------------


def _stop_jpk_frame(source, destination, n_unscanned_lines, from_top=False):
    """
    Copy a .jpk file, writing JPK's no-data value over the last lines scanned.

    Every image page is a 32-bit integer page, so the value is written into the
    raw page data in place, as JPK does for lines not scanned.
    """
    shutil.copyfile(source, destination)
    with tifffile.TiffFile(destination) as tif:
        byte_order = tif.byteorder  # the sample files are big-endian
        pages = [
            (list(page.dataoffsets), page.rowsperstrip, page.shape, page.dtype)
            for page in tif.pages[1:]
            if page.compression == 1
        ]
    with open(destination, "r+b") as file:
        for strip_offsets, rows_per_strip, shape, dtype in pages:
            assert dtype.itemsize == 4
            row_bytes = shape[1] * 4
            if from_top:
                rows = range(n_unscanned_lines)
            else:
                rows = range(shape[0] - n_unscanned_lines, shape[0])
            no_data_row = np.full(
                shape[1], JPK_NO_DATA, dtype=dtype.newbyteorder(byte_order)
            ).tobytes()
            for row in rows:
                strip, row_in_strip = divmod(row, rows_per_strip)
                file.seek(strip_offsets[strip] + row_in_strip * row_bytes)
                file.write(no_data_row)


@pytest.fixture
def stopped_jpk_folder(resource_path, tmp_path):
    """Return the sample JPK folder, with the last frame stopped 10 lines early."""
    source_folder = resource_path / "jpk_folder_0"
    folder = tmp_path / "stopped"
    folder.mkdir()
    sources = sorted(source_folder.glob("*.jpk"))
    for source in sources[:-1]:
        shutil.copyfile(source, folder / source.name)
    _stop_jpk_frame(sources[-1], folder / sources[-1].name, 10)
    return folder, sources[-1].name


def test_jpk_folder_unscanned_lines_are_recorded_not_changed(
    stopped_jpk_folder, caplog
):
    """Test that a JPK folder's unscanned lines are recorded, not changed."""
    folder, last_name = stopped_jpk_folder
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(folder, channel="height_trace")
    last, metadata = stack.data[-1], stack.frame_metadata[-1]
    # Stored rows 502-511 are the first 10 rows once flipped (flip_image=True).
    assert np.isfinite(stack.data).all()
    assert (last[:10] == metadata["no_data_value"]).all()
    assert (last[10:] != metadata["no_data_value"]).all()
    assert metadata["unscanned_lines"] == 10
    assert metadata["no_data_pixels"] == 10 * 512
    assert [m["unscanned_lines"] for m in stack.frame_metadata[:-1]] == [0] * (
        stack.n_frames - 1
    )
    assert all(m["no_data_value"] is None for m in stack.frame_metadata[:-1])
    (warning,) = _no_data_warnings(caplog)
    assert f"frame {stack.n_frames - 1} ({last_name}): 10 of 512 lines" in warning
    assert "no_data_to_nan" in warning


def test_jpk_folder_no_data_to_nan(resource_path, stopped_jpk_folder):
    """Test that no_data_to_nan sets a JPK folder's unscanned lines to NaN."""
    folder, _ = stopped_jpk_folder
    complete = load_afm_stack(resource_path / "jpk_folder_0", channel="height_trace")
    stopped = load_afm_stack(folder, channel="height_trace")
    out = _run(stopped, "no_data_to_nan")
    assert np.isnan(out[-1][:10]).all()
    np.testing.assert_array_equal(out[-1][10:], complete.data[-1][10:])
    np.testing.assert_array_equal(out[:-1], complete.data[:-1])


def _set_no_data_pixels(path, positions):
    """Write JPK's no-data value at (stored row, column) positions of every page."""
    with tifffile.TiffFile(path) as tif:
        byte_order = tif.byteorder
        pages = [
            (list(page.dataoffsets), page.rowsperstrip, page.shape, page.dtype)
            for page in tif.pages[1:]
            if page.compression == 1
        ]
    with open(path, "r+b") as file:
        for strip_offsets, rows_per_strip, shape, dtype in pages:
            value = np.array(JPK_NO_DATA, dtype=dtype.newbyteorder(byte_order))
            for row, column in positions:
                strip, row_in_strip = divmod(row, rows_per_strip)
                file.seek(strip_offsets[strip] + (row_in_strip * shape[1] + column) * 4)
                file.write(value.tobytes())


def _copy_sample_folder(resource_path, tmp_path, name):
    folder = tmp_path / name
    folder.mkdir()
    sources = sorted((resource_path / "jpk_folder_0").glob("*.jpk"))
    for source in sources:
        shutil.copyfile(source, folder / source.name)
    return folder, sources


def test_jpk_folder_stray_pixel(resource_path, tmp_path, caplog):
    """One no-data pixel, as near the start of many real frames: counted."""
    folder, sources = _copy_sample_folder(resource_path, tmp_path, "stray")
    _set_no_data_pixels(folder / sources[0].name, [(505, 6)])
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(folder, channel="height_trace")
    assert stack.frame_metadata[0]["unscanned_lines"] == 0
    assert stack.frame_metadata[0]["no_data_pixels"] == 1
    (warning,) = _no_data_warnings(caplog)
    assert "1 frame with a few isolated pixels (1 to 1 per frame)" in warning
    assert "lines not scanned" not in warning
    out = _run(stack, "no_data_to_nan")
    assert np.isnan(out[0]).sum() == 1
    assert np.isnan(out[0][511 - 505, 6])  # flipped on loading


def test_jpk_folder_many_scattered_pixels(resource_path, tmp_path, caplog):
    """Over 1% scattered no-data pixels (tip losing the surface): named."""
    folder, sources = _copy_sample_folder(resource_path, tmp_path, "lost")
    positions = [
        (row, column) for row in range(0, 512, 2) for column in range(0, 512, 50)
    ]
    _set_no_data_pixels(folder / sources[1].name, positions)
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(folder, channel="height_trace")
    assert stack.frame_metadata[1]["no_data_pixels"] == len(positions)
    assert stack.frame_metadata[1]["unscanned_lines"] == 0
    (warning,) = _no_data_warnings(caplog)
    assert f"frame 1 ({sources[1].name}): {len(positions)} of 262144 pixels" in (
        warning
    )
    assert np.isnan(_run(stack, "no_data_to_nan")[1]).sum() == len(positions)


def test_complete_jpk_folder(resource_path, caplog):
    """Test that a complete JPK folder records no missing data and no warning."""
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(resource_path / "jpk_folder_0", channel="height_trace")
    assert not _no_data_warnings(caplog)
    assert all(m["no_data_pixels"] == 0 for m in stack.frame_metadata)
    assert all(m["no_data_value"] is None for m in stack.frame_metadata)
    raw = stack.data.copy()
    np.testing.assert_array_equal(_run(stack, "no_data_to_nan"), raw)


def test_unscanned_pixels_follow_the_flip(resource_path, tmp_path):
    """Test that unscanned pixels follow the image flip."""
    source = sorted((resource_path / "jpk_folder_0").glob("*.jpk"))[0]
    path = tmp_path / "frame.jpk"
    _stop_jpk_frame(source, path, 3)
    flipped = _unscanned_pixels(path, "height_trace", flip_image=True)
    stored = _unscanned_pixels(path, "height_trace", flip_image=False)
    assert flipped[:3].all() and not flipped[3:].any()
    assert stored[-3:].all() and not stored[:-3].any()


def test_unscanned_pixels_unknown_channel_or_file(resource_path, tmp_path):
    """Test that an unknown channel or unreadable file gives None."""
    source = sorted((resource_path / "jpk_folder_0").glob("*.jpk"))[0]
    assert _unscanned_pixels(source, "no_such_channel", flip_image=True) is None
    not_a_tiff = tmp_path / "broken.jpk"
    not_a_tiff.write_bytes(b"not a tiff")
    assert _unscanned_pixels(not_a_tiff, "height_trace", flip_image=True) is None


def test_processing_after_no_data_to_nan_skips_unscanned_lines(stopped_jpk_folder):
    """Levelling and zero-mean leave the scanned rows finite."""
    folder, _ = stopped_jpk_folder
    stack = load_afm_stack(folder, channel="height_trace")
    last = _run(
        stack, "no_data_to_nan", "remove_plane", "row_median_align", "zero_mean"
    )[-1]
    assert np.isnan(last[:10]).all()
    assert np.isfinite(last[10:]).all()
    assert np.nanmean(last) == pytest.approx(0.0, abs=1e-6)


# --- .h5-jpk -----------------------------------------------------------------


def _stop_h5jpk(source, path, n_lines, lines=128, width=128):
    """Copy the sample, setting the last frame's last lines to the no-data value."""
    shutil.copyfile(source, path)
    with h5py.File(path, "r+") as file:
        measurement = file["Measurement_000"]
        for name in measurement:
            if not name.startswith("Channel_"):
                continue
            for dataset in measurement[name].values():
                if dataset.ndim == 2 and dataset.shape[1] > 1:
                    column = dataset[:, -1]
                    column[(lines - n_lines) * width :] = JPK_NO_DATA
                    dataset[:, -1] = column


def test_h5jpk_unscanned_lines(resource_path, tmp_path, caplog):
    """Test that .h5-jpk unscanned lines are recorded and scanned values kept."""
    path = tmp_path / "stopped.h5-jpk"
    _stop_h5jpk(resource_path / "sample_0.h5-jpk", path, 5)
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(path, channel="height_trace")
    complete = load_afm_stack(resource_path / "sample_0.h5-jpk", channel="height_trace")
    metadata = stack.frame_metadata[-1]
    assert metadata["unscanned_lines"] == 5
    assert metadata["no_data_pixels"] == 5 * 128
    assert (stack.data[-1][:5] == metadata["no_data_value"]).all()  # flipped
    # The placeholder does not change the unit of the scanned values.
    np.testing.assert_allclose(stack.data[-1][5:], complete.data[-1][5:])
    np.testing.assert_allclose(stack.data[:-1], complete.data[:-1])
    assert stack.frame_metadata[0]["unscanned_lines"] == 0
    assert stack.frame_metadata[0]["no_data_value"] is None
    (warning,) = _no_data_warnings(caplog)
    assert "frame 3: 5 of 128 lines" in warning
    out = _run(stack, "no_data_to_nan")
    assert np.isnan(out[-1][:5]).all() and np.isfinite(out[-1][5:]).all()


def test_h5jpk_unit_guess_ignores_the_placeholder(resource_path, tmp_path, monkeypatch):
    """With no unit in the file the unit is guessed from scanned values only."""
    from playnano.io.formats import read_h5jpk

    def no_unit(channel_group):
        raise KeyError("no unit")

    path = tmp_path / "stopped.h5-jpk"
    _stop_h5jpk(resource_path / "sample_0.h5-jpk", path, 5)
    monkeypatch.setattr(read_h5jpk, "_get_z_unit_h5", no_unit)
    stack = load_afm_stack(path, channel="height_trace")
    complete = load_afm_stack(resource_path / "sample_0.h5-jpk", channel="height_trace")
    np.testing.assert_allclose(stack.data[-1][5:], complete.data[-1][5:])
    assert np.isnan(_run(stack, "no_data_to_nan")[-1][:5]).all()


def test_complete_h5jpk(resource_path, caplog):
    """Test that a complete .h5-jpk file records no missing data and no warning."""
    with caplog.at_level(logging.WARNING):
        stack = load_afm_stack(
            resource_path / "sample_0.h5-jpk", channel="height_trace"
        )
    assert not _no_data_warnings(caplog)
    assert [m["unscanned_lines"] for m in stack.frame_metadata] == [0] * 4
