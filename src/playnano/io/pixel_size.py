"""
Check for non-square pixels when a file is loaded, and resample them if asked.

AFM images can be recorded with different pixel sizes along the fast-scan (X)
and slow-scan (Y) axes, for example a 1 µm x 1 µm area scanned with 512 samples
per line and 256 lines (1.95 nm x 3.91 nm pixels). playNano uses one pixel size,
the X size, for both axes, so for such data, distances along Y, and areas and
volumes, are wrong.

The readers store each frame's Y pixel size as ``frame_pixel_size_y_nm`` in its
frame metadata. :func:`playnano.io.loader.load_afm_stack` then calls
:func:`check_pixel_sizes`, which either warns or, with ``square_pixels=True``,
resamples the frames with :func:`resample_to_square_pixels`.

Where this module is used
-------------------------
:func:`check_pixel_sizes` is called in one place, at the end of
:func:`playnano.io.loader.load_afm_stack`, so it runs on every loaded file.
``square_pixels`` reaches it by these routes:

- :meth:`playnano.afm_stack.AFMImageStack.load_data` (``square_pixels=``);
- :func:`playnano.processing.core.process_stack` (``square_pixels=``);
- the ``--square-pixels`` option of ``play``, ``process``, ``analyze`` and
  ``wizard``, passed from :mod:`playnano.cli.entrypoint` through
  :mod:`playnano.cli.handlers` to :mod:`playnano.cli.actions`, which calls
  one of the two above.

:func:`frame_pixel_sizes` is used only in this module and the tests.

Related code elsewhere:

- each reader in :mod:`playnano.io.formats` works out the Y size and passes it
  to :func:`playnano.utils.io_utils.build_frame_metadata`;
- :class:`~playnano.afm_stack.AFMImageStack` warns when the pixel size changes
  during a recording (a separate check, run when a stack is made), and keeps
  ``pixel_size_nm`` equal to the first frame's size after frames are removed;
- :mod:`playnano.io.export_data` writes the stack's pixel size to OME-TIFF,
  NPZ and HDF5 files.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from playnano import __version__ as playnano_version
from playnano.afm_stack import AFMImageStack

logger = logging.getLogger(__name__)

#: Relative difference between the X and Y pixel sizes above which pixels are
#: treated as non-square.
NON_SQUARE_TOLERANCE = 0.01

#: How resampled frames are interpolated, as recorded in ``stack.acquisition``.
RESAMPLING_METHOD = (
    "linear interpolation between pixel centres along the resampled axis; "
    "edge pixels take the nearest value"
)


def frame_pixel_sizes(stack: AFMImageStack) -> list[tuple[float, float]]:
    """
    Return each frame's X and Y pixel sizes, in nm.

    Parameters
    ----------
    stack : AFMImageStack
        The stack.

    Returns
    -------
    list of tuple of float
        ``(x, y)`` for each frame. X is the frame's ``frame_pixel_size_nm`` (or
        the stack's ``pixel_size_nm``); Y is its ``frame_pixel_size_y_nm``, or
        the X size if the reader did not record one.
    """
    pixel_sizes = []
    for frame_index, metadata in enumerate(stack.frame_metadata):
        pixel_size_x = stack.scaling_for_frame(frame_index)
        if pixel_size_x is None:
            pixel_size_x = stack.pixel_size_nm
        pixel_size_y = metadata.get("frame_pixel_size_y_nm")
        pixel_sizes.append(
            (pixel_size_x, pixel_size_x if pixel_size_y is None else pixel_size_y)
        )
    return pixel_sizes


def _is_square(pixel_size_x: float, pixel_size_y: float) -> bool:
    """Return True if the two sizes differ by at most ``NON_SQUARE_TOLERANCE``."""
    return abs(pixel_size_y - pixel_size_x) <= NON_SQUARE_TOLERANCE * min(
        pixel_size_x, pixel_size_y
    )


def _describe_frames(frame_indices: list[int], n_frames: int) -> str:
    """Return "every frame" or "frames 0, 3–5" for a warning."""
    if len(frame_indices) == n_frames:
        return "every frame"
    ranges = []
    start = previous = frame_indices[0]
    for frame_index in frame_indices[1:]:
        if frame_index != previous + 1:
            ranges.append((start, previous))
            start = frame_index
        previous = frame_index
    ranges.append((start, previous))
    text = ", ".join(
        str(first) if first == last else f"{first}–{last}" for first, last in ranges
    )
    return f"frame {text}" if len(frame_indices) == 1 else f"frames {text}"


def _resample_axis(frame: np.ndarray, axis: int, new_length: int) -> np.ndarray:
    """
    Resample one axis of a frame to ``new_length`` pixels by linear interpolation.

    Pixel centres are mapped so the first and last pixels cover the same
    distance as before; new centres beyond the first or last old centre take
    that pixel's value. Values are combined only where both weights are
    non-zero, so a NaN affects only the new pixels interpolated from it.
    """
    old_length = frame.shape[axis]
    positions = (np.arange(new_length) + 0.5) * old_length / new_length - 0.5
    positions = np.clip(positions, 0, old_length - 1)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, old_length - 1)
    weight = positions - lower
    shape = [1, 1]
    shape[axis] = new_length
    weight = weight.reshape(shape)
    lower_values = np.take(frame, lower, axis=axis)
    upper_values = np.take(frame, upper, axis=axis)
    blended = lower_values * (1 - weight) + upper_values * weight
    blended = np.where(weight == 0, lower_values, blended)
    return np.where(weight == 1, upper_values, blended)


def check_pixel_sizes(
    stack: AFMImageStack, square_pixels: bool = False
) -> AFMImageStack:
    """
    Warn about non-square pixels, or resample them to square pixels.

    Parameters
    ----------
    stack : AFMImageStack
        A stack just loaded from a file.
    square_pixels : bool, optional
        If True, resample frames with non-square pixels with
        :func:`resample_to_square_pixels`. If False, log a warning naming the X
        and Y sizes. Default is False.

    Returns
    -------
    AFMImageStack
        The same stack, resampled in place if ``square_pixels`` is True and its
        pixels are not square.

    Raises
    ------
    ValueError
        From :func:`resample_to_square_pixels`.
    """
    pixel_sizes = frame_pixel_sizes(stack)
    non_square = [
        frame_index
        for frame_index, (pixel_size_x, pixel_size_y) in enumerate(pixel_sizes)
        if not _is_square(pixel_size_x, pixel_size_y)
    ]
    if not non_square:
        return stack
    if square_pixels:
        return resample_to_square_pixels(stack)
    pixel_size_x, pixel_size_y = pixel_sizes[non_square[0]]
    logger.warning(
        "%s: pixels are not square in %s: %.4g nm along X (fast scan) and %.4g nm "
        "along Y (slow scan). playNano uses the X size for both axes, so distances "
        "along Y, and areas and volumes, are wrong. Load with square_pixels=True "
        "(--square-pixels on the command line) to resample to square pixels.",
        stack.file_path.name,
        _describe_frames(non_square, stack.n_frames),
        pixel_size_x,
        pixel_size_y,
    )
    return stack


def resample_to_square_pixels(stack: AFMImageStack) -> AFMImageStack:
    """
    Resample frames with non-square pixels so their pixels are square.

    The axis with the larger pixel size is resampled to the smaller size, so no
    measured lines are dropped. Pixel centres keep their positions, so almost
    every value along the resampled axis is interpolated from the two nearest
    measured values, not measured; resampling adds no detail. Interpolation is
    linear, which never creates heights outside the range of those two values
    (cubic interpolation can overshoot at steep edges). A NaN affects only the
    interpolated values next to it. Frames whose pixels are already square are
    left unchanged.

    Parameters
    ----------
    stack : AFMImageStack
        A stack just loaded from an instrument file, with nothing processed.

    Returns
    -------
    AFMImageStack
        The same stack, changed in place: ``data``, ``pixel_size_nm`` and each
        resampled frame's ``frame_pixel_size_nm`` and
        ``frame_pixel_size_y_nm``. ``stack.acquisition["resampled_to_square_pixels"]``
        records what was done (see Notes).

    Raises
    ------
    ValueError
        If the stack already has processed data or masks (resample when loading
        the original file instead), or if frames have different pixel sizes so
        that resampling would give frames of different shapes (split the stack
        into frames with one pixel size first).

    Notes
    -----
    The record holds ``original_shape`` (height, width), ``shape``,
    ``resampled_axis`` (``"x"``, ``"y"`` or ``"both"``), ``frames`` (the indices of
    the resampled frames), ``runs``, ``method``, ``playnano_version`` and ``note``.
    ``runs`` has one entry for each run of consecutive resampled frames with the
    same pixel sizes (one entry, unless the pixel size changes during the
    recording), holding:

    - ``frames``: ``[first, last]``;
    - ``original_pixel_size_nm``: ``{"x": ..., "y": ...}``;
    - ``target_pixel_size_nm``: the smaller of the two;
    - ``pixel_size_nm``: ``{"x": ..., "y": ...}`` achieved.

    The achieved pixel sizes are the scan size divided by the new number of
    pixels, so they can differ from the target by less than one pixel's worth of
    rounding. Only the nominal pixel sizes read from the file are made equal;
    errors in the scanner's calibration are not corrected.
    """
    if stack.processed or stack.masks:
        raise ValueError(
            "Cannot resample a stack that already has processed data or masks; "
            "load the original instrument file with square_pixels=True instead."
        )
    n_frames, height, width = stack.data.shape
    pixel_sizes = frame_pixel_sizes(stack)
    new_shapes = []
    for pixel_size_x, pixel_size_y in pixel_sizes:
        if _is_square(pixel_size_x, pixel_size_y):
            new_shapes.append((height, width))
            continue
        target = min(pixel_size_x, pixel_size_y)
        new_shapes.append(
            (
                int(round(height * pixel_size_y / target)),
                int(round(width * pixel_size_x / target)),
            )
        )
    if len(set(new_shapes)) > 1:
        raise ValueError(
            "Cannot resample to square pixels: frames have different pixel sizes, "
            "so the resampled frames would have different shapes. Keep only frames "
            "with one pixel size first (for example stack[start:stop]), then "
            "resample them."
        )
    new_height, new_width = new_shapes[0]
    if (new_height, new_width) == (height, width):
        return stack

    output_dtype = (
        stack.data.dtype if np.issubdtype(stack.data.dtype, np.floating) else float
    )
    resampled = np.empty((n_frames, new_height, new_width), dtype=output_dtype)
    resampled_frames = []
    for frame_index, (pixel_size_x, pixel_size_y) in enumerate(pixel_sizes):
        frame = stack.data[frame_index].astype(output_dtype, copy=False)
        if _is_square(pixel_size_x, pixel_size_y):
            resampled[frame_index] = frame
            continue
        if new_height != height:
            frame = _resample_axis(frame, 0, new_height)
        if new_width != width:
            frame = _resample_axis(frame, 1, new_width)
        resampled[frame_index] = frame
        metadata = stack.frame_metadata[frame_index]
        metadata["frame_pixel_size_nm"] = pixel_size_x * width / new_width
        metadata["frame_pixel_size_y_nm"] = pixel_size_y * height / new_height
        resampled_frames.append(frame_index)

    runs = _resampling_runs(resampled_frames, pixel_sizes, stack.frame_metadata)
    if new_height != height and new_width != width:
        resampled_axis = "both"
    else:
        resampled_axis = "y" if new_height != height else "x"
    record: dict[str, Any] = {
        "original_shape": [height, width],
        "shape": [new_height, new_width],
        "resampled_axis": resampled_axis,
        "frames": resampled_frames,
        "runs": runs,
        "method": RESAMPLING_METHOD,
        "playnano_version": playnano_version,
        "note": (
            "Only the nominal pixel sizes read from the file were made equal; "
            "errors in the scanner's calibration are not corrected."
        ),
    }
    stack.data = resampled
    if 0 in resampled_frames:
        stack.pixel_size_nm = float(stack.frame_metadata[0]["frame_pixel_size_nm"])
    stack.acquisition["resampled_to_square_pixels"] = record
    for run in runs:
        first, last = run["frames"]
        logger.info(
            "%s: resampled %s from %d x %d pixels (%.4g nm x %.4g nm) to %d x %d "
            "pixels (%.4g nm) by linear interpolation, so pixels are square.",
            stack.file_path.name,
            _describe_frames(list(range(first, last + 1)), n_frames),
            height,
            width,
            run["original_pixel_size_nm"]["y"],
            run["original_pixel_size_nm"]["x"],
            new_height,
            new_width,
            run["pixel_size_nm"]["x"],
        )
    return stack


def _resampling_runs(
    resampled_frames: list[int],
    original_pixel_sizes: list[tuple[float, float]],
    frame_metadata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Group resampled frames into runs with the same pixel sizes, for the record.

    A run is consecutive resampled frames whose original X and Y sizes are equal
    (to within a relative 1e-6). Frames left unchanged break a run.

    Parameters
    ----------
    resampled_frames : list of int
        Indices of the resampled frames, in order.
    original_pixel_sizes : list of tuple of float
        ``(x, y)`` of every frame before resampling, in nm.
    frame_metadata : list of dict
        The frame metadata after resampling, holding the achieved sizes.

    Returns
    -------
    list of dict
        ``frames`` (``[first, last]``), ``original_pixel_size_nm``,
        ``target_pixel_size_nm`` and ``pixel_size_nm`` for each run.
    """
    runs: list[dict[str, Any]] = []
    for frame_index in resampled_frames:
        original_x, original_y = original_pixel_sizes[frame_index]
        if runs:
            previous = runs[-1]
            same_size = np.allclose(
                [original_x, original_y],
                [
                    previous["original_pixel_size_nm"]["x"],
                    previous["original_pixel_size_nm"]["y"],
                ],
                rtol=1e-6,
                atol=0.0,
            )
            if same_size and previous["frames"][1] == frame_index - 1:
                previous["frames"][1] = frame_index
                continue
        metadata = frame_metadata[frame_index]
        runs.append(
            {
                "frames": [frame_index, frame_index],
                "original_pixel_size_nm": {"x": original_x, "y": original_y},
                "target_pixel_size_nm": min(original_x, original_y),
                "pixel_size_nm": {
                    "x": metadata["frame_pixel_size_nm"],
                    "y": metadata["frame_pixel_size_y_nm"],
                },
            }
        )
    return runs
