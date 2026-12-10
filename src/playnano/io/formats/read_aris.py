"""
Load Asylum Research ``.aris`` high-speed AFM files as an AFMImageStack.

ARIS files are HDF5 files. Frames can differ in scan size, so each frame's
pixel size is stored in its ``frame_metadata`` entry as
``frame_pixel_size_nm``; the stack's ``pixel_size_nm`` is that of the first
frame.

Channels with a length unit (heights, and amplitude, which ARIS files store
in metres) are converted to nm, like the other readers. Other channels, such
as phase in degrees, are returned in the units stored in the file.
"""

import logging
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from playnano.afm_stack import AFMImageStack
from playnano.utils.io_utils import (
    HEIGHT_UNITS,
    build_frame_metadata,
    convert_height_units_to_nm,
    decode_hdf5_attr,
    guess_height_data_units,
)

logger = logging.getLogger(__name__)


def _parse_aris_start(value: str) -> datetime | None:
    """
    Parse ARIS StartTime ('YYYY-MM-DD HH:MM:SS.ffffff... +HHMM') to aware datetime.

    ARIS stamps go to sub-microseconds; Python's %f is 6 digits, so trim any excess
    (e.g. '.638777400' -> '.638777').
    """
    if value is None:
        return None
    s = str(value).strip()
    # trim fractional seconds to 6 digits so %f parses
    if "." in s:
        head, tail = s.split(".", 1)
        frac, _, rest = tail.partition(" ")
        s = f"{head}.{frac[:6]} {rest}" if rest else f"{head}.{frac[:6]}"
    for fmt in ("%Y-%m-%d %H:%M:%S.%f %z", "%Y-%m-%d %H:%M:%S %z"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _get_channel_names(info: h5py.Group) -> list[str]:
    """
    Extract and decode channel names from the ARIS HDF5 DataSetInfo group.

    Parameters
    ----------
    info : h5py.Group
        The '/DataSetInfo' group of the ARIS file.

    Returns
    -------
    list of str
        Decoded channel names.
    """
    return [decode_hdf5_attr(name) for name in info.attrs["ChannelNames"]]


def _aris_global_pixel_to_nm_scaling_h5(info: h5py.Group) -> float:
    """
    Extract pixel-to-nanometre scaling from an ARIS HDF5 DataSetInfo Global group.

    This uses the fast scan axis (FastScanSize) in meters and converts the physical
    scan size to nanometres per pixel based on the number of pixels per line
    (ScanPoints).

    FastScanSize (in meters) / ScanPoints (number of pixels) * 1e9

    Parameters
    ----------
    info : h5py.Group
        HDF5 group containing the metadata associated with a DataSet (DataSetInfo).

    Returns
    -------
    float
        Real-world size of a single pixel in nanometres.

    Raises
    ------
    KeyError
        If required attributes are missing.
    ValueError
        If ScanPoints is zero.
    """

    try:
        scan_width = info["Global/Parameters/Scan"].attrs[
            "FastScanSize"
        ]  # physical length in meters
        pixel_scan_width = info["Global/Parameters/Scan"].attrs[
            "ScanPoints"
        ]  # number of pixels

        if pixel_scan_width == 0:
            raise ValueError(
                "Pixel count (ScanPoints) is zero; cannot compute scaling."
            )

        return (scan_width / pixel_scan_width) * 1e9

    except KeyError as e:
        missing = e.args[0]
        raise KeyError(
            f"Missing required attribute '{missing}' in HDF5 measurement group."
        ) from e


def _get_channel_unit(info: h5py.Group, channel: str) -> str | None:
    """
    Return the unit of a channel's values, or None if the file does not say.

    Read from the ``DataUnits`` attribute of
    ``/DataSetInfo/Global/Channels/<channel>/ImageDims``. Some ARIS files store
    it as Latin-1 bytes (for example ``°`` for phase), which are decoded here.
    ``µ`` and ``μ`` are written as ``u``, so ``µm`` becomes ``um``.

    Parameters
    ----------
    info : h5py.Group
        The ``/DataSetInfo`` group.
    channel : str
        Channel name.

    Returns
    -------
    str or None
        The unit, for example ``"m"`` or ``"°"``.
    """
    try:
        unit = info["Global/Channels"][channel]["ImageDims"].attrs["DataUnits"]
    except KeyError:
        return None
    if isinstance(unit, bytes):
        try:
            unit = unit.decode("utf-8")
        except UnicodeDecodeError:
            unit = unit.decode("latin-1")
    else:
        unit = str(unit)
        try:
            unit.encode("utf-8")
        except UnicodeEncodeError:
            # h5py passes undecodable bytes through as surrogates.
            unit = unit.encode("utf-8", "surrogateescape").decode("latin-1")
    unit = unit.strip().replace("\u00b5", "u").replace("\u03bc", "u")
    return unit or None


def _to_nm_if_length(images: np.ndarray, unit: str | None, channel: str) -> np.ndarray:
    """
    Convert a channel to nm if its unit is a length.

    Parameters
    ----------
    images : numpy.ndarray
        The channel's frames, in the units stored in the file.
    unit : str or None
        The channel's unit from :func:`_get_channel_unit`. If None, the unit
        is guessed from the range of the data and a warning is logged.
    channel : str
        Channel name, used in log messages.

    Returns
    -------
    numpy.ndarray
        The frames in nm if the unit is a length, otherwise unchanged.
    """
    if unit is None:
        unit = guess_height_data_units(images)
        logger.warning(
            "Channel '%s' has no DataUnits; guessed '%s' from the data range.",
            channel,
            unit,
        )
    if unit in HEIGHT_UNITS:
        logger.debug("Converting channel '%s' from %s to nm.", channel, unit)
        return convert_height_units_to_nm(images, unit)
    logger.info("Channel '%s' is in '%s'; not converted to nm.", channel, unit)
    return images


def _get_sorted_frame_keys(data: h5py.Group) -> list[str]:
    """
    Return frame keys sorted numerically.

    ARIS frame datasets use keys like 'Frame 0', 'Frame 1', 'Frame 2'... .

    Parameters
    ----------
    data : h5py.Group
        The '/DataSet/Resolution 0' group containing frame datasets.

    Returns
    -------
    list of str
        Sorted frame keys.
    """
    data_keys = list(data.keys())
    return sorted(data_keys, key=lambda k: int(k.split()[1]))


def load_frames_and_scaling(
    data: h5py.Group,
    info: h5py.Group,
    selected_ch: str,
) -> tuple[np.ndarray, list[float]]:
    """
    Read every frame of one channel and work out each frame's pixel size.

    Parameters
    ----------
    data : h5py.Group
        The ``/DataSet/Resolution 0`` group, holding one group per frame.
    info : h5py.Group
        The ``/DataSetInfo`` group, holding the scan parameters and any changes
        made to them during the recording.
    selected_ch : str
        Channel to read.

    Returns
    -------
    image_stack : numpy.ndarray
        Frames in time order, shape (n_frames, height, width), in the units
        stored in the file.
    pixel_sizes_nm : list of float
        Pixel size of each frame, in nm. Frames without their own scan size use
        the global one.
    """
    sorted_keys = _get_sorted_frame_keys(data)

    initial_pixel_size_nm = _aris_global_pixel_to_nm_scaling_h5(info)
    initial_scan_pixel_width = info["Global/Parameters/Scan"].attrs["ScanPoints"]

    frames = []
    pixel_sizes_nm = []
    for frame_key in sorted_keys:
        frames.append(data[frame_key][selected_ch]["Image"][:])
        # If the scan size changes it is recorded in the per frame record in the
        # metadata group
        try:
            new_scan_width = info["Frames"][frame_key]["Parameters"]["Scan"].attrs[
                "FastScanSize"
            ]
        except (KeyError, AttributeError):
            new_scan_width = None

        if new_scan_width is None:
            pixel_sizes_nm.append(initial_pixel_size_nm)
        else:
            try:
                new_scan_points = info["Frames"][frame_key]["Parameters"]["Scan"].attrs[
                    "ScanPoints"
                ]
            except (KeyError, AttributeError):
                new_scan_points = None
            if new_scan_points is None:
                new_pixel_size = (new_scan_width / initial_scan_pixel_width) * 1e9
            else:
                new_pixel_size = (new_scan_width / new_scan_points) * 1e9

            pixel_sizes_nm.append(new_pixel_size)

    image_stack = np.stack(frames)

    return image_stack, pixel_sizes_nm


def _frame_scan_attr(info: h5py.Group, frame_key: str, name: str) -> float | None:
    """Return a scan parameter changed for one frame, or None if not changed."""
    try:
        return float(info["Frames"][frame_key]["Parameters"]["Scan"].attrs[name])
    except (KeyError, AttributeError, TypeError, ValueError):
        return None


def load_slow_axis_pixel_sizes(
    data: h5py.Group, info: h5py.Group, n_lines: int
) -> list[float | None]:
    """
    Work out each frame's pixel size along the slow-scan (Y) axis.

    This is the frame's ``SlowScanSize`` divided by its number of lines. A
    frame that changes ``FastScanSize`` without recording ``SlowScanSize``
    keeps the recording's ratio of slow to fast scan size.

    Parameters
    ----------
    data : h5py.Group
        The ``/DataSet/Resolution 0`` group, holding one group per frame.
    info : h5py.Group
        The ``/DataSetInfo`` group.
    n_lines : int
        Number of lines (image rows) in each frame.

    Returns
    -------
    list of float or None
        Y pixel size of each frame, in nm, in time order; all None if the file
        does not record ``SlowScanSize``.
    """
    scan = info["Global/Parameters/Scan"].attrs
    sorted_keys = _get_sorted_frame_keys(data)
    if "SlowScanSize" not in scan or not n_lines:
        return [None] * len(sorted_keys)
    slow_scan_size = float(scan["SlowScanSize"])
    fast_scan_size = float(scan["FastScanSize"])
    pixel_sizes_y_nm = []
    for frame_key in sorted_keys:
        frame_slow = _frame_scan_attr(info, frame_key, "SlowScanSize")
        frame_fast = _frame_scan_attr(info, frame_key, "FastScanSize")
        if frame_slow is None and frame_fast is not None and fast_scan_size:
            frame_slow = frame_fast * slow_scan_size / fast_scan_size
        if frame_slow is None:
            frame_slow = slow_scan_size
        pixel_sizes_y_nm.append(frame_slow / n_lines * 1e9)
    return pixel_sizes_y_nm


def load_aris(
    file_path: Path | str,
    channel: str,
) -> AFMImageStack:
    """
    Load an Asylum Research ``.aris`` file.

    Parameters
    ----------
    file_path : str or pathlib.Path
        The ``.aris`` file.
    channel : str
        Channel to load, for example ``"HeightTrace"``, ``"HeightRetrace"``,
        ``"AmplitudeRetrace"`` or ``"PhaseRetrace"``; the names depend on the
        file.

    Returns
    -------
    AFMImageStack
        The stack. Channels with a length unit are in nm; others (such as
        phase) are in the units stored in the file. If the file gives no unit
        for the channel, it is guessed from the data range and a warning is
        logged. Each ``frame_metadata`` entry holds ``timestamp`` (s from the
        first frame), ``frame_pixel_size_nm`` (X), ``frame_pixel_size_y_nm``
        (Y), ``line_rate`` (the global scan rate, in lines per second) and
        ``start_epoch_ms`` (if the file records its start time).

    Raises
    ------
    ValueError
        If the channel is not in the file, or the number of frame times does
        not match the number of frames.
    """
    file_path = Path(file_path)
    with h5py.File(file_path, "r") as file:
        data = file[
            "/DataSet/Resolution 0"
        ]  # where the image data is stored per frame per channel
        info = file["/DataSetInfo"]  # where image metadata, channel names etc.

        file_channels = _get_channel_names(info)

        if channel in file_channels:
            selected_ch = channel
        else:
            raise ValueError(
                f"Channel '{channel}' is not in {file_path.name}. "
                f"Available channels: {', '.join(file_channels)}."
            )

        image_stack, pixel_sizes_nm = load_frames_and_scaling(data, info, selected_ch)
        pixel_sizes_y_nm = load_slow_axis_pixel_sizes(data, info, image_stack.shape[1])
        image_stack = _to_nm_if_length(
            image_stack, _get_channel_unit(info, selected_ch), selected_ch
        )

        # Read timestamps and line_rate
        timestamps = info["Series"]["Time"][:]
        if len(timestamps) != image_stack.shape[0]:
            raise ValueError(
                f"Timestamp count ({len(timestamps)}) does not match frame count ({image_stack.shape[0]})."  # noqa
            )
        line_rate = info["Global/Parameters/Scan"].attrs[
            "ScanRate"
        ]  # TODO: honour per-frame ScanRate overrides (it can change between frames)

        # Absolute time (aware, sub-ms): base epoch + per-frame Series/Time offset
        start_dt = _parse_aris_start(
            decode_hdf5_attr(info["Global"].attrs.get("StartTime"))
        )
        base_ms = int(start_dt.timestamp() * 1000) if start_dt is not None else None

        def _epoch_ms(i):
            return (
                None
                if base_ms is None
                else base_ms + int(round(float(timestamps[i]) * 1000))
            )

        # Compose per-frame metadata list
        frame_metadata = []
        for frame in range(image_stack.shape[0]):
            frame_metadata.append(
                build_frame_metadata(
                    timestamp=float(timestamps[frame])
                    - float(timestamps[0]),  # seconds from frame 0
                    frame_pixel_size_nm=pixel_sizes_nm[frame],
                    frame_pixel_size_y_nm=pixel_sizes_y_nm[frame],
                    line_rate=float(line_rate),
                    start_epoch_ms=_epoch_ms(frame),
                )
            )

        return AFMImageStack(
            data=image_stack,
            pixel_size_nm=pixel_sizes_nm[0],
            channel=channel,
            file_path=str(file_path),
            frame_metadata=frame_metadata,
        )
