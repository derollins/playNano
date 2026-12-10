"""
Load JPK ``.h5-jpk`` high-speed AFM files as an AFMImageStack.

All frames are read from one HDF5 file. Channels with a length unit (for example
m) are converted to nm; see :func:`apply_z_unit_conversion`.
"""

import logging
from pathlib import Path

import h5py
import numpy as np

from playnano.afm_stack import AFMImageStack
from playnano.utils.io_utils import (
    HEIGHT_UNITS,
    JPK_NO_DATA,
    build_frame_metadata,
    convert_height_units_to_nm,
    count_no_data,
    decode_hdf5_attr,
    guess_height_data_units,
    log_no_data_frames,
)

logger = logging.getLogger(__name__)


def _attr_to_bool(attr: bytes | str | bool | int | float) -> bool:
    """
    Convert an attribute to a boolean value.

    Parameters
    ----------
    attr : bytes, str, bool, int, or float
        The attribute to convert.

    Returns
    -------
    bool
        The boolean interpretation of the value.
    """
    if isinstance(attr, (bytes, str)):
        return decode_hdf5_attr(attr).strip().lower() == "true"
    return bool(attr)


def _discover_available_channels(f: h5py.File) -> dict[str, str]:
    """
    Discover all available scan channels in the HDF5 file.

    Parameters
    ----------
    f : h5py.File
        The open HDF5 file.

    Returns
    -------
    dict[str, str]
        Mapping of channel names (e.g. 'height_trace') to their full HDF5 path.

    Notes
    -----
    Assumes a single ``Measurement_*`` group per file (frames are the columns of each
    channel dataset, not separate measurements). If several measurements are present,
    only the first occurrence of each channel key is kept, so downstream only ever
    reads that one measurement — see the guard in :func:`load_h5jpk`.
    """
    channel_map = {}
    for m_key, m_group in f.items():
        if not m_key.startswith("Measurement_"):
            continue
        for c_key in m_group.keys():
            if not c_key.startswith("Channel_"):
                continue

            c_group = m_group[c_key]
            name = c_group.attrs.get("channel.name")
            if name is None:
                continue

            retrace = _attr_to_bool(c_group.attrs.get("retrace", False))
            tr_rt = "retrace" if retrace else "trace"
            full_key = f"{decode_hdf5_attr(name).strip().lower()}_{tr_rt}"
            full_path = f"{m_key}/{c_key}"
            # NOTE: first-wins. With multiple Measurement_* groups this silently
            # ignores all but the first; load_h5jpk asserts there's only one.
            if full_key not in channel_map:
                channel_map[full_key] = full_path
    return channel_map


def _get_channel_info(f: h5py.File, channel: str) -> tuple[h5py.Group, h5py.Group, str]:
    """
    Get the measurement group, channel group, and dataset name for a given channel.

    Parameters
    ----------
    f : h5py.File
        The open HDF5 file.
    channel : str
        The channel name to look for (e.g. 'height_trace').

    Returns
    -------
    tuple[h5py.Group, h5py.Group, str]
        A tuple containing the measurement group, channel group, and dataset name.
    """
    channel_map = _discover_available_channels(f)
    if channel not in channel_map:
        raise ValueError(
            f"Channel '{channel}' is not in {Path(f.filename).name}. "
            f"Available channels: {', '.join(channel_map)}."
        )
    channel_path = channel_map[channel]
    channel_group = f[channel_path]
    measurement_key = channel_path.split("/")[0]
    measurement_group = f[measurement_key]

    # Read the actual dataset name from the group (robust to camelCase like
    # 'MeasuredHeight') rather than reconstructing it from the channel string.
    data_keys = [k for k in channel_group if k != "thumbnail"]
    if not data_keys:
        raise ValueError(f"No data dataset found in channel group '{channel_path}'.")

    if len(data_keys) != 1:
        logger.warning(
            "Channel '%s' has %d non-thumbnail datasets %s; using the first.",
            channel,
            len(data_keys),
            data_keys,
        )

    dataset_name = data_keys[0]

    return measurement_group, channel_group, dataset_name


def _get_z_scaling_h5(channel_group: h5py.Group) -> tuple[float, float]:
    """
    Extract the Z scaling multiplier and offset from an HDF5 channel group.

    Parameters
    ----------
    channel_group : h5py.Group
        The HDF5 group corresponding to a specific channel
        (e.g. /Measurement_000/Channel_001).

    Returns
    -------
    tuple[float, float]
        A tuple containing the scaling multiplier and offset.

    Notes
    -----
    Defaults to (1.0, 0.0) if attributes are not present.
    """
    try:
        multiplier = float(channel_group.attrs["net-encoder.scaling.multiplier"])
    except KeyError:
        multiplier = 1.0
        logger.warning(
            "Missing attribute 'net-encoder.scaling.multiplier'. "
            "Defaulting to multiplier = 1.0."
        )

    try:
        offset = float(channel_group.attrs["net-encoder.scaling.offset"])
    except KeyError:
        offset = 0.0
        logger.warning(
            "Missing attribute 'net-encoder.scaling.offset'. "
            "Defaulting to offset = 0.0."
        )

    logger.debug(f"Z value scaling: multiplier = {multiplier}, offset = {offset}")
    return multiplier, offset


def _get_z_unit_h5(channel_group: h5py.Group) -> str | None:
    """
    Extract the Z unit from an HDF5 channel group.

    Parameters
    ----------
    channel_group : h5py.Group
        The HDF5 group corresponding to a specific channel
        (e.g. /Measurement_000/Channel_001).

    Returns
    -------
    string
        The unit of the z data values (e.g. 'm', 'V', 'deg') or None if absent.

    Notes
    -----
    Defaults to None if attribute is not present.
    """
    try:
        raw = channel_group.attrs.get("net-encoder.scaling.unit.unit")
        if raw is None:
            logger.warning(
                "Missing attribute 'net-encoder.scaling.unit.unit'; unit unknown."
            )
            return None
        return decode_hdf5_attr(raw).strip()
    except Exception as e:
        logger.warning(f"Failed to read z unit, returning None: {e}")
        return None


def _get_image_shape(measurement_group: h5py.Group) -> tuple[int, int]:
    """
    Extract pixel width and height from an HDF5 JPK measurement group.

    The pixel dimensions are used to determine image shape.

    Parameters
    ----------
    measurement_group : h5py.Group
        HDF5 group corresponding to a Measurement (e.g. '/Measurement_000').

    Returns
    -------
    tuple[int, int]
        A tuple representing the image shape as (height_px, width_px).

    Raises
    ------
    KeyError
        If required attributes are missing in the measurement group.
    """
    try:
        width_px = measurement_group.attrs[
            "position-pattern.grid.ilength"
        ]  # number of pixels
        height_px = measurement_group.attrs[
            "position-pattern.grid.jlength"
        ]  # number of pixels

        return (height_px, width_px)

    except KeyError as e:
        missing = e.args[0]
        raise KeyError(
            f"Missing required attribute '{missing}' in HDF5 measurement group."
        ) from e


def _jpk_pixel_to_nm_scaling_h5(measurement_group: h5py.Group) -> float:
    """
    Extract pixel-to-nanometre scaling from an HDF5 JPK measurement group.

    This uses the fast scan axis (u/i) and converts the physical scan size to
    nanometres per pixel based on the scan length and pixel count.

    Parameters
    ----------
    measurement_group : h5py.Group
        HDF5 group corresponding to a Measurement (e.g. '/Measurement_000').

    Returns
    -------
    float
        Real-world size of a single pixel in nanometres.

    Raises
    ------
    KeyError
        If required attributes are missing in the measurement group.
    """
    try:
        ulength = measurement_group.attrs[
            "position-pattern.grid.ulength"
        ]  # physical length in meters
        ilength = measurement_group.attrs[
            "position-pattern.grid.ilength"
        ]  # number of pixels

        if ilength == 0:
            raise ValueError("Pixel count (ilength) is zero; cannot compute scaling.")

        # A negative length marks a flipped axis; the size is its magnitude.
        return (abs(ulength) / ilength) * 1e9

    except KeyError as e:
        missing = e.args[0]
        raise KeyError(
            f"Missing required attribute '{missing}' in HDF5 measurement group."
        ) from e


def _jpk_slow_axis_pixel_size_h5(measurement_group: h5py.Group) -> float | None:
    """
    Return the pixel size along the slow-scan (Y) axis, in nm.

    This is the slow-axis scan length (``position-pattern.grid.vlength``, in
    metres) divided by the number of lines (``position-pattern.grid.jlength``).

    Parameters
    ----------
    measurement_group : h5py.Group
        HDF5 group of the measurement (e.g. '/Measurement_000').

    Returns
    -------
    float or None
        The Y pixel size, or None if either attribute is missing or the number
        of lines is zero.
    """
    attrs = measurement_group.attrs
    try:
        # A negative length marks a flipped axis; the size is its magnitude.
        vlength = abs(float(attrs["position-pattern.grid.vlength"]))
        jlength = int(attrs["position-pattern.grid.jlength"])
    except (KeyError, TypeError, ValueError):
        return None
    if jlength == 0:
        return None
    return vlength / jlength * 1e9


def _is_bidirectional_h5(measurement_group: h5py.Group) -> bool:
    """Bidirectional (interlaced) scanning, read directly from measurement attrs."""
    return _attr_to_bool(
        measurement_group.attrs.get(
            "environment.fast-imaging.feed-forward-parameters.yaxis.interlace", False
        )
    )


def _get_motion_h5(measurement_group: h5py.Group) -> str | None:
    """Slow-axis frame direction, usually either 'topDown' or 'bottomUp'."""
    motion = measurement_group.attrs.get("motion")
    return decode_hdf5_attr(motion).strip() if motion is not None else None


def _frame_times_h5(measurement_group: h5py.Group) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-frame start/end times as epoch-millisecond int64 arrays.

    From the ``meta-data/start-times`` and ``meta-data/end-times`` datasets, which
    carry one entry per frame (aligned with the channel dataset's frame axis).
    """
    start_time = measurement_group["meta-data/start-times"][:].ravel().astype("int64")
    end_time = measurement_group["meta-data/end-times"][:].ravel().astype("int64")
    return start_time, end_time


def _get_line_rate(measurement_group: h5py.Group) -> float:
    """
    Extract image line rate from an HDF5 JPK measurement group.

    The line rate is the scan speed in terms of lines per second,
    i.e. the speed of imaging in fast scan lines / second.

    Parameters
    ----------
    measurement_group : h5py.Group
        HDF5 group corresponding to a Measurement (e.g. '/Measurement_000').

    Returns
    -------
    float
        The line rate of imaging in lines per second.

    Raises
    ------
    KeyError
        If required attributes are missing in the measurement group.
    """
    try:
        line_rate = measurement_group.attrs[
            "timing-settings.scanRate"
        ]  # scan lines per second

        return line_rate

    except KeyError as e:
        missing = e.args[0]
        raise KeyError(
            f"Missing required attribute '{missing}' in HDF5 measurement group."
        ) from e


def _frame_timing_h5(
    measurement_group: h5py.Group, num_frames: int, height_px: int
) -> tuple[np.ndarray, np.ndarray, list[int | None]]:
    """
    Per-frame timestamps (s from first frame), durations (s), and start epoch-ms.

    Primary: real ``meta-data/start-times``/``end-times`` (ms precision; captures
    real inter-frame jitter and uneven frame lengths).

    Fallback (only if those are missing or mis-sized): scan-rate timing, halved when
    interlaced.
    """
    try:
        start_time, end_time = _frame_times_h5(measurement_group)
        if len(start_time) != num_frames or len(end_time) != num_frames:
            raise ValueError(
                f"timing entries ({len(start_time)}) != frame count ({num_frames})"
            )
        timestamps = (start_time - start_time[0]) / 1000.0  # seconds from first frame
        durations = (end_time - start_time) / 1000.0  # duration in seconds
        start_ms = [int(s) for s in start_time]  # UNIX epoch ms for each frame
    except (KeyError, ValueError) as exc:
        logger.warning(
            "Per-frame start/end times unavailable (%s); "
            "using scan-rate timing for the entire stack.",
            exc,
        )
        try:
            rate = float(_get_line_rate(measurement_group))
        except KeyError:
            rate = None
        if not rate:
            raise ValueError(
                "No per-frame times and no scan rate; cannot time frames."
            ) from exc
        interval = height_px / rate  # slow lines / line rate
        if _is_bidirectional_h5(measurement_group):
            interval /= 2.0  # bidirectional images at ~2x
        timestamps = np.arange(num_frames) * interval
        durations = np.full(num_frames, float(interval))
        start_ms = [None] * num_frames
    return timestamps, durations, start_ms


def _guess_and_standardize_units_to_nm(image_stack: np.ndarray) -> np.ndarray:
    """
    Convert height data to nanometers for metric data.

    Attempts to guess the unit from data range; defaults to 'nm' on failure.

    Parameters
    ----------
    image_stack : np.ndarray
        AFM height data array (2D or 3D).

    Returns
    -------
    np.ndarray
        Height data converted to nanometers.
    """
    try:
        height_unit = guess_height_data_units(image_stack)
        logger.info(f"Guessed that the height unit is {height_unit}")
    except Exception as e:
        height_unit = "nm"
        logger.warning(f"Failed to guess height unit, defaulting to 'nm': {e}")
    image_stack[:] = convert_height_units_to_nm(image_stack, height_unit)
    return image_stack


def apply_z_unit_conversion(
    images: np.ndarray, channel_group: h5py.Group, channel: str = "height_trace"
) -> np.ndarray:
    """
    Convert a channel's values to nm if it has a length unit.

    Parameters
    ----------
    images : numpy.ndarray
        Channel values, already z-scaled.
    channel_group : h5py.Group
        The channel's group, whose attributes give the unit.
    channel : str, optional
        Channel name, used only in log messages. Default is ``"height_trace"``.

    Returns
    -------
    numpy.ndarray
        The values in nm if the unit is a length; unchanged if it is ``"V"``,
        ``"v"`` or ``"deg"``. If the unit is missing or not recognised, it is
        guessed from the range of the data, falling back to nm.
    """
    try:
        z_unit = _get_z_unit_h5(channel_group)
    except Exception as e:
        logger.warning(f"Could not read unit for channel '{channel}': {e}")
        z_unit = None

    if z_unit is not None and z_unit in HEIGHT_UNITS:
        images = convert_height_units_to_nm(images, z_unit)
    elif z_unit is not None and z_unit in ["V", "v", "deg"]:
        pass  # No conversion needed
    else:
        images = _guess_and_standardize_units_to_nm(images)

    return images


def load_h5jpk(
    file_path: Path | str, channel: str, flip_image: bool = True
) -> AFMImageStack:
    """
    Load a JPK ``.h5-jpk`` file.

    Each frame is reshaped from the channel's data, z-scaled and converted to nm
    (see :func:`apply_z_unit_conversion`). Frame times come from the file's
    start and end time records; if they are missing, they are worked out from the
    scan rate, allowing for interlaced (bidirectional) scanning.

    Parameters
    ----------
    file_path : str or pathlib.Path
        The ``.h5-jpk`` file.
    channel : str
        Channel to load, for example ``"height_trace"``,
        ``"measuredheight_trace"``, ``"amplitude_retrace"`` or
        ``"phase_trace"``: the channel name in lower case, ``_``, then
        ``trace`` or ``retrace``.
    flip_image : bool, optional
        Flip each frame vertically. Default is True.

    Returns
    -------
    AFMImageStack
        The stack. Each ``frame_metadata`` entry holds ``timestamp`` (s from
        the first frame), ``frame_pixel_size_nm`` (X),
        ``frame_pixel_size_y_nm`` (Y), ``line_rate``,
        ``frame_duration_s``, ``start_epoch_ms``, ``scan_direction``,
        ``unscanned_lines`` and ``no_data_pixels``.
        ``stack.acquisition["bidirectional"]`` records whether the scan was
        interlaced.

    Raises
    ------
    ValueError
        If the channel is not in the file.

    Notes
    -----
    Pixel size, interlacing and scan direction are set per measurement, so they
    are the same for every frame. Only the first measurement in the file is read;
    a warning is logged if there are more.

    Pixels holding JPK's "no data" value (2**31 - 1 in the raw data) are
    handled as in :func:`~playnano.io.formats.read_jpk_folder.load_jpk_folder`:
    loaded as stored and counted in each frame's metadata (whole lines not
    scanned when a recording is stopped partway through a frame in
    ``unscanned_lines``, all such pixels in ``no_data_pixels``, and the value
    they loaded as in ``no_data_value``), for the ``no_data_to_nan``
    processing step. They are left out when the height unit has to be
    guessed. Seen in ``.jpk`` files; assumed to be the same in ``.h5-jpk``.
    """
    file_path = Path(file_path)

    with h5py.File(file_path, "r") as f:
        # This reader assumes ONE measurement per file, with frames stored as the
        # columns of each channel dataset. Multi-measurement files (frames split
        # across Measurement_000/001/...) are not yet supported and so only their
        # first measurement is read.
        measurements = [k for k in f if k.startswith("Measurement_")]
        if len(measurements) > 1:
            logger.warning(
                "%s: %d measurements found; reading only '%s', "
                "frames in later measurements will be ignored.",
                file_path.name,
                len(measurements),
                measurements[0],
            )

        measurement_group, channel_group, dataset_name = _get_channel_info(f, channel)

        # Load raw image data: shape (pixels, frames)
        raw_images = channel_group[dataset_name][:]
        # Pixels without data (lines not scanned when a recording stops partway
        # through a frame, and scattered pixels) hold JPK's "no data" value.
        # They are loaded as stored, but kept out of the unit guess below.
        unscanned = (
            raw_images == JPK_NO_DATA
            if np.issubdtype(raw_images.dtype, np.integer)
            else np.zeros(raw_images.shape, dtype=bool)
        )

        # Apply Z scaling and offset
        scaling, offset = _get_z_scaling_h5(channel_group)
        images = ((raw_images * scaling) + offset).astype(float)
        no_data_value = None
        if unscanned.any():
            # The conversion only multiplies by a factor; work it out on a
            # pixel with data and apply it to the placeholder too.
            loaded_value = float(JPK_NO_DATA * scaling + offset)
            images[unscanned] = np.nan
            reference_index = np.flatnonzero(~unscanned & (images != 0))
            reference_value = (
                images.flat[reference_index[0]] if reference_index.size else None
            )
            images = apply_z_unit_conversion(images, channel_group, channel)
            factor = (
                images.flat[reference_index[0]] / reference_value
                if reference_value is not None
                else 1.0
            )
            no_data_value = loaded_value * factor
            images[unscanned] = no_data_value
        else:
            # Convert to nm if necessary
            images = apply_z_unit_conversion(images, channel_group, channel)

        # Get image shape and number of frames
        height_px, width_px = _get_image_shape(measurement_group)
        num_frames = images.shape[1]

        # Reshape each column vector (height, width) to get (num_frames, height, width)
        image_stack = np.empty((num_frames, height_px, width_px), dtype=images.dtype)
        unscanned_lines, no_data_pixels = [], []
        no_data_frames: list[tuple[int, str, int, int, int, int, float]] = []
        for i in range(num_frames):
            frame = images[:, i].reshape((height_px, width_px))
            if flip_image:
                frame = np.flipud(frame)
            image_stack[i] = frame
            lines, pixels = count_no_data(
                unscanned[:, i].reshape((height_px, width_px))
            )
            unscanned_lines.append(lines)
            no_data_pixels.append(pixels)
            if pixels:
                no_data_frames.append(
                    (
                        i,
                        "",
                        lines,
                        height_px,
                        pixels,
                        height_px * width_px,
                        no_data_value,
                    )
                )
        log_no_data_frames(file_path.name, no_data_frames)

        # --- timing + scan mode (measurement-level, constant across frames) ---
        timestamps, frame_durations, start_ms = _frame_timing_h5(
            measurement_group, num_frames, height_px
        )
        bidirectional = _is_bidirectional_h5(measurement_group)
        scan_direction = _get_motion_h5(measurement_group)
        pixel_size_nm = _jpk_pixel_to_nm_scaling_h5(measurement_group)
        pixel_size_y_nm = _jpk_slow_axis_pixel_size_h5(measurement_group)
        try:
            line_rate = _get_line_rate(measurement_group)
        except KeyError:
            line_rate = None

        # Compose per-frame metadata list
        frame_metadata = [
            build_frame_metadata(
                timestamp=timestamps[i],
                frame_pixel_size_nm=pixel_size_nm,
                frame_pixel_size_y_nm=pixel_size_y_nm,
                line_rate=line_rate,
                frame_duration_s=frame_durations[i],
                start_epoch_ms=start_ms[i],
                scan_direction=scan_direction,
                unscanned_lines=unscanned_lines[i],
                no_data_pixels=no_data_pixels[i],
                no_data_value=no_data_value if no_data_pixels[i] else None,
            )
            for i in range(num_frames)
        ]

        afm = AFMImageStack(
            data=image_stack,
            pixel_size_nm=pixel_size_nm,
            channel=channel,
            file_path=str(file_path),
            frame_metadata=frame_metadata,
        )
        afm.acquisition["bidirectional"] = bool(bidirectional)
    return afm
