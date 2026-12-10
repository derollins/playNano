"""
Load a folder of JPK ``.jpk`` image files, one per frame, as an AFMImageStack.

Files are read with AFMReader, which converts height and amplitude channels to
nm. Frame timing, scan direction and the slow-axis (Y) pixel size are read from
the files' TIFF tags. Frames are ordered by acquisition time if every file has a
distinct StartDate tag, else by file name with numbers compared numerically
(frame_2 before frame_10).
"""

import logging
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tifffile
from AFMReader.jpk import load_jpk

from playnano.afm_stack import AFMImageStack
from playnano.io.formats._afmreader import unpack_afmreader_result
from playnano.io.formats._frame_order import natural_sort_key, order_frame_files
from playnano.utils.io_utils import (
    JPK_NO_DATA,
    build_frame_metadata,
    count_no_data,
    log_no_data_frames,
)

logger = logging.getLogger(__name__)

# ratio 1.0 for standard scanning
# ratio 0.5 for bidirectional scanning
_BIDIRECTIONAL_RATIO_THRESHOLD = 0.7

TAG_START_DATE = "32771"
TAG_END_DATE = "32774"
TAG_SETTINGS = "32791"
TAG_GRID_VLENGTH = "32835"  # slow-axis scan length, in metres
TAG_GRID_JLENGTH = "32839"  # number of lines
TAG_CHANNEL_NAME = "32848"  # channel name on each image page, e.g. "height"
TAG_TRACE_RETRACE = "32849"  # 0 for trace, otherwise retrace


def _extract_scan_rate(jpk_file: Path) -> float:
    """
    Extract the scan rate in lines per second from a .jpk image file.

    This is the 'Scanrate-Frequency' tag in the JPK TIFF metadata (tag 0x8049) and
    covers the whole trace and retrace including the overscan. For bidirectional
    scanning, the effective scan rate of the image is half this value.

    Parameters
    ----------
    jpk_file : Path
        Path to a .jpk file.

    Returns
    -------
    float
        The scan rate of the image in fast scan lines per second.
    """
    with tifffile.TiffFile(jpk_file) as tif:
        return (
            tif.pages[0].tags["32841"].value
        )  # Return the Scan Rate attribute from the tiff tag value.


def _parse_jpk_date(value: str) -> datetime:
    """
    Parse a JPK date tag ('yyyy-MM-dd HH:mm:ss[.SSS] zz') to a naive datetime.

    Keeps milliseconds when present, drops the trailing timezone abbreviation,
    and tolerates files without the fractional-seconds part.
    """
    body = " ".join(str(value).split()[:2])  # drop 'BST'/'GMT'
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(body, fmt)
        except ValueError:
            continue
    raise ValueError(f"unparseable JPK date: {value!r}")


def _frame_times(jpk_file: Path) -> tuple[datetime, datetime]:
    """
    Extract frame start and end times from a .jpk image file metadata.

    (start, end) datetimes of one image, from StartDate (0x8003 hex, 32771 dec) /
    EndDate (0x8006 hex, 32774 dec). And convert to naive datetimes (drop timezone).
    """
    with tifffile.TiffFile(jpk_file) as tif:
        tg = tif.pages[0].tags
        return _parse_jpk_date(tg[TAG_START_DATE].value), _parse_jpk_date(
            tg[TAG_END_DATE].value
        )


def _to_epoch_ms(dt: datetime | None) -> int | None:
    """Naive JPK datetime -> Unix epoch ms (naive assumed UTC)."""
    return (
        None if dt is None else int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
    )


def _bidirectional_from_timing(
    duration_s, scanrate_hz, slow_lines, thresh=_BIDIRECTIONAL_RATIO_THRESHOLD
) -> tuple[bool, float]:
    """
    Infer bidirectional (interlaced) scanning from frame duration and scan rate.

    Infer interlace from documented tags only. Interlaced frames take ~half the naive
    slow_lines/scanrate time -> ratio ~0.5; normal ~1.0.
    """
    ratio = duration_s * scanrate_hz / slow_lines
    return ratio < thresh, ratio


def _bidirectional_from_blob(jpk_file: Path) -> bool:
    """
    Read bidirectional (interlaced) scanning from the JPK TIFF metadata settings blob.

    The 0x8017 (32791) tag contains a text blob with key-value pairs, including
    fast-imaging.feed-forward-parameters.yaxis.interlace = true/false which indicates
    bidirectional scanning.
    """
    with tifffile.TiffFile(jpk_file) as tif:
        tg = tif.pages[0].tags
        blob = tg[TAG_SETTINGS].value if TAG_SETTINGS in tg else ""

    def grab(k: str) -> str | None:
        match = re.search(re.escape(k) + r"\s*:\s*([^\n]+)", blob)
        return match.group(1) if match else None

    yaxis_interlace = grab("fast-imaging.feed-forward-parameters.yaxis.interlace")

    if yaxis_interlace is None:
        logger.warning(
            "Interlace setting not found in %s. Assuming False (likely not HS).",
            jpk_file,
        )
        return False

    return yaxis_interlace.strip().lower() == "true"


def _frame_timing(
    jpk_files, lines_per_frame
) -> tuple[np.ndarray, np.ndarray, list[datetime | None]]:
    """
    Per-frame timestamps (s from first frame) and durations (s).

    Primary: real StartDate/EndDate tags (ms precision, correct for interlaced and
    standard alike, and captures real inter-frame jitter / dropped frames).
    Fallback (if any date is unreadable): scan-rate timing, halved when interlaced.

    Notes
    -----
    If any frame contains unreadable or missing StartDate/EndDate metadata,
    timing falls back to scan-rate estimation for the entire stack to ensure
    a consistent timestamp source across all frames.
    """
    try:
        starts, ends = zip(*(_frame_times(fp) for fp in jpk_files), strict=False)
        t0 = starts[0]
        timestamps = np.array([(s - t0).total_seconds() for s in starts])
        durations = np.array(
            [(e - s).total_seconds() for s, e in zip(starts, ends, strict=False)]
        )
    except (KeyError, ValueError) as exc:
        rate = _extract_scan_rate(jpk_files[0])  # lines per second
        if not rate:
            raise ValueError(
                f"No StartDate/EndDate and no scan rate in {jpk_files[0].name}; "
                f"cannot time frames."
            ) from exc
        logger.warning(
            "One or more JPK StartDate/EndDate tags were unreadable (%s); "
            "using scan-rate timing for the entire stack.",
            exc,
        )
        interval = lines_per_frame / rate
        if _bidirectional_from_blob(jpk_files[0]):
            interval /= 2.0  # bidirectional images at ~2x
        timestamps = np.arange(len(jpk_files)) * interval
        durations = np.full(len(jpk_files), interval)
        starts = [None] * len(jpk_files)
    return timestamps, durations, list(starts)


def _scan_direction(jpk_file: Path) -> str:
    """
    Read scan direction from JPK TIFF Motion tag (0x804B / 32843).

    Returns
    -------
    str
        Typically 'bottomUp' or 'topDown'.
    """
    with tifffile.TiffFile(jpk_file) as tif:
        return str(tif.pages[0].tags["32843"].value)


def _slow_axis_pixel_size(jpk_file: Path) -> float | None:
    """
    Read the pixel size along the slow-scan (Y) axis, in nm.

    This is the slow-axis scan length (Grid-vLength tag, 0x8043 / 32835, in
    metres) divided by the number of lines (Grid-jLength tag, 0x8047 / 32839).

    Returns
    -------
    float or None
        The Y pixel size, or None if a tag is missing or the number of lines is
        zero.
    """
    with tifffile.TiffFile(jpk_file) as tif:
        tags = tif.pages[0].tags
        try:
            # A negative length marks a flipped axis; the size is its magnitude.
            vlength = abs(float(tags[TAG_GRID_VLENGTH].value))
            jlength = int(tags[TAG_GRID_JLENGTH].value)
        except (KeyError, TypeError, ValueError):
            return None
    if jlength == 0:
        return None
    return vlength / jlength * 1e9


def _unscanned_pixels(
    jpk_file: Path, channel: str, flip_image: bool
) -> np.ndarray | None:
    """
    Return which pixels of a channel have no data, or None if unknown.

    JPK writes :data:`~playnano.utils.io_utils.JPK_NO_DATA` (2**31 - 1) in the
    raw data for pixels without valid data: the lines not scanned when a
    recording is stopped partway through a frame, and scattered pixels (often
    one near the start of a frame). AFMReader scales
    that value like real data, so it is found here in the raw page instead. The
    page is chosen as AFMReader chooses it (channel name and trace/retrace
    tags), and flipped the same way.

    Parameters
    ----------
    jpk_file : pathlib.Path
        The ``.jpk`` file.
    channel : str
        Channel name as given to AFMReader, for example ``"height_trace"``.
    flip_image : bool
        Whether the image was flipped vertically on loading.

    Returns
    -------
    numpy.ndarray of bool or None
        True where the pixel has no data, in the loaded orientation; None
        if the channel's page cannot be found.
    """
    try:
        with tifffile.TiffFile(jpk_file) as tif:
            for page in tif.pages[1:]:  # page 0 is the thumbnail
                tags = page.tags
                if TAG_CHANNEL_NAME not in tags or TAG_TRACE_RETRACE not in tags:
                    continue
                direction = "trace" if tags[TAG_TRACE_RETRACE].value == 0 else "retrace"
                if f"{tags[TAG_CHANNEL_NAME].value}_{direction}" == channel:
                    unscanned = page.asarray() == JPK_NO_DATA
                    return np.flipud(unscanned) if flip_image else unscanned
    except (OSError, ValueError, KeyError, tifffile.TiffFileError):
        return None
    return None


def load_jpk_folder(
    folder_path: Path | str, channel: str, flip_image: bool = True
) -> AFMImageStack:
    """
    Load a folder of ``.jpk`` files as one stack.

    Parameters
    ----------
    folder_path : str or pathlib.Path
        Folder of ``.jpk`` files, one per frame (the extension may be in any
        case). See Notes for the frame order.
    channel : str
        Channel to load, for example ``"height_trace"``; the same names as
        AFMReader's ``load_jpk``.
    flip_image : bool, optional
        Passed to AFMReader's ``load_jpk``, which flips each frame vertically
        from the row order stored in the file; playNano does not flip again.
        Same meaning as in :func:`~playnano.io.formats.read_h5jpk.load_h5jpk`.
        Default is True.

    Returns
    -------
    AFMImageStack
        The stack. ``pixel_size_nm`` is the first frame's; each
        ``frame_metadata`` entry holds ``timestamp`` (s from the first frame),
        ``frame_pixel_size_nm`` (X), ``frame_pixel_size_y_nm`` (Y),
        ``line_rate``, ``frame_duration_s``,
        ``start_epoch_ms``, ``scan_direction``, ``unscanned_lines``,
        ``no_data_pixels`` and ``no_data_value`` (see Notes).
        ``stack.acquisition["bidirectional"]`` records whether the scan was
        interlaced, worked out from the frame timing.

    Raises
    ------
    ValueError
        If ``folder_path`` is not a folder, or the frames differ in shape.
    FileNotFoundError
        If the folder has no ``.jpk`` files.

    Notes
    -----
    JPK saves a video as a folder named after the time recording started, for
    example ``imaging-15.25.49.419``, holding one file per frame named after
    the time that frame was saved, for example
    ``save_AB1-2025.01.29-15.25.49.455.jpk``,
    ``save_AB1-2025.01.29-15.25.53.740.jpk``. Every ``.jpk`` file in the
    folder is loaded as one stack.

    The files do not record a frame index, so frames are put in acquisition
    order like this:

    1. If every file has a recorded time and no two are equal, by time.
    2. Otherwise by file name, with numbers compared as numbers
       (``frame_2`` before ``frame_10``).

    A warning is logged when the time order differs from the name order.
    ``stack.acquisition["frame_order"]`` records which rule was used
    (``"acquisition_time"`` or ``"file_name"``) and
    ``stack.acquisition["frame_order_source"]`` the time field, if any.
    The time is each file's ``StartDate`` tag (millisecond precision). For
    folders named as above, name order and time order agree.

    JPK marks pixels without valid data with a "no data" value: whole lines
    when a recording is stopped partway through a frame, and scattered pixels.
    AFMReader scales it like real data, so these pixels load as a height that
    was never measured. They are loaded unchanged. Each frame's
    ``unscanned_lines`` counts the whole lines, ``no_data_pixels`` all such
    pixels and ``no_data_value`` is the value they loaded as. One warning names
    the frames (see :func:`~playnano.utils.io_utils.log_no_data_frames`) and
    recommends the ``no_data_to_nan`` processing step, which sets them to NaN
    as a recorded step.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a directory.")

    jpk_files = sorted(
        (f for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".jpk"),
        key=natural_sort_key,
    )

    if not jpk_files:
        raise FileNotFoundError(f"No .jpk files found in {folder}.")

    logger.info(f"Found {len(jpk_files)} .jpk files.")

    # Frame order: by StartDate if every file has a distinct one, else by name.
    start_dates = []
    for fp in jpk_files:
        try:
            start_dates.append(_frame_times(fp)[0])
        except (KeyError, ValueError):
            start_dates.append(None)
    order, frame_order = order_frame_files(jpk_files, start_dates, "StartDate")
    jpk_files = [jpk_files[i] for i in order]

    # Load first image to get shape, pixel size and scan rate
    first_img, first_pixel_size_nm, _ = unpack_afmreader_result(
        load_jpk(jpk_files[0], channel, flip_image=flip_image)
    )

    height_px, width_px = first_img.shape
    dtype = first_img.dtype
    scan_rate = _extract_scan_rate(jpk_files[0])

    # Preallocate image stack
    num_frames = len(jpk_files)
    image_stack = np.empty((num_frames, height_px, width_px), dtype=dtype)

    # Real per-frame timing (ms precision) with interlace-aware fallback
    timestamps, frame_durations, starts = _frame_timing(jpk_files, height_px)

    if starts[0] is not None:  # dates present -> documented-tag inference
        bidirectional, _ = _bidirectional_from_timing(
            float(np.median(frame_durations)),
            scan_rate,
            height_px,  # height_px = slow_lines per frame
        )
    else:  # dates missing -> we already fell back; blob
        bidirectional = _bidirectional_from_blob(jpk_files[0])

    frame_metadata = []
    no_data_frames: list[tuple[int, str, int, int, int, int, float]] = []

    # Load all images
    for i, fpath in enumerate(jpk_files):
        logger.debug(f"Loading {fpath.name}")
        # AFMReader does the flip; no additional flipping needed.
        # If you do want to flip the image as part of processing then use the
        # provenance tracked "flip_vertical" processing step through the
        # ProcessingPipeline on the AFMImageStack after loading.
        img, px_size_nm, _ = unpack_afmreader_result(
            load_jpk(fpath, channel, flip_image=flip_image)
        )
        if img.shape != (height_px, width_px):
            raise ValueError(f"Inconsistent image shape in {fpath}")
        image_stack[i] = img
        no_data = _unscanned_pixels(fpath, channel, flip_image)
        unscanned_lines = no_data_pixels = no_data_value = None
        if no_data is not None and no_data.shape == img.shape:
            unscanned_lines, no_data_pixels = count_no_data(no_data)
            if no_data_pixels:
                # The value these pixels loaded as, read from the data itself
                # so no_data_to_nan can find exactly these pixels.
                no_data_value = float(image_stack[i][no_data][0])
                no_data_frames.append(
                    (
                        i,
                        fpath.name,
                        unscanned_lines,
                        height_px,
                        no_data_pixels,
                        no_data.size,
                        no_data_value,
                    )
                )

        scan_direction = _scan_direction(fpath)
        pixel_size_y_nm = _slow_axis_pixel_size(fpath)

        # Compose per-frame metadata list
        frame_metadata.append(
            build_frame_metadata(
                timestamp=float(timestamps[i]),
                frame_pixel_size_nm=px_size_nm,
                frame_pixel_size_y_nm=pixel_size_y_nm,
                line_rate=scan_rate,
                frame_duration_s=float(frame_durations[i]),
                start_epoch_ms=_to_epoch_ms(starts[i]),
                scan_direction=scan_direction,
                unscanned_lines=unscanned_lines,
                no_data_pixels=no_data_pixels,
                no_data_value=no_data_value,
            )
        )
    log_no_data_frames(folder.name, no_data_frames)

    afm = AFMImageStack(
        data=image_stack,
        pixel_size_nm=first_pixel_size_nm,  # stack-level fallback/reference value
        channel=channel,
        file_path=str(folder),
        frame_metadata=frame_metadata,
    )
    afm.acquisition["bidirectional"] = bool(bidirectional)
    afm.acquisition["frame_order"] = frame_order
    afm.acquisition["frame_order_source"] = (
        "StartDate" if frame_order == "acquisition_time" else None
    )
    return afm
