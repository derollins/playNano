"""
Load a folder of Bruker NanoScope ``.spm`` files, one per frame, as an AFMImageStack.

Files are read with AFMReader, which returns heights in nm. Frames are put in
acquisition order (see :func:`load_spm_folder`).

Timing: if every file's header has ``Relative frame time``, those times give
``timestamp`` (s from the first frame) and ``frame_duration_s`` (the time to
the next frame), which include any pause between frames. Otherwise, if every
file's ``Date`` is different, ``timestamp`` is taken from ``Date`` (one-second
precision) and ``frame_duration_s`` is lines / ``Scan Rate``. Otherwise the
whole stack uses an even interval of lines / ``Scan Rate``.

``scan_direction`` is stored per frame, because NanoScope time series can
alternate between up and down frames. ``start_epoch_ms`` comes from each
file's ``Date``.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from AFMReader import spm

from playnano.afm_stack import AFMImageStack
from playnano.io.formats._afmreader import unpack_afmreader_result
from playnano.io.formats._frame_order import natural_sort_key, order_frame_files
from playnano.utils.io_utils import build_frame_metadata

logger = logging.getLogger(__name__)


def parse_spm_header(file_path, max_bytes=65536):
    """
    Read the text header of an ``.spm`` file into a dict.

    The header is a list of ``key: value`` lines, each starting with a
    backslash, at the start of the file before the binary image data.

    Parameters
    ----------
    file_path : str or pathlib.Path
        The ``.spm`` file.
    max_bytes : int, optional
        Number of bytes to read from the start of the file. Enough for the
        fields this reader uses in typical files; very long headers may need
        more. Default is 65536.

    Returns
    -------
    dict
        Header keys mapped to their values, both as str. Values keep their
        units. Malformed lines are skipped.
    """
    header_dict = {}
    with open(file_path, "rb") as f:
        raw = f.read(max_bytes)
        text = raw.decode("latin1", errors="ignore")

    for line in text.splitlines():
        if line.startswith("\\"):
            try:
                key, value = line[1:].split(":", 1)
                header_dict[key.strip()] = value.strip()
            except ValueError:
                continue  # skip malformed lines
    return header_dict


def _first_float(header, key):
    """Return leading numeric part of ``header[key]`` (strips unit suffix), or None."""
    # NanoScope values often carry units, e.g. 'Scan Rate: 3.38041' but also
    # 'Slow Axis Size: 1000 nm' or 'Scan Size: 503.906 503.906 nm'. Taking the
    # first whitespace-delimited token gets the number without needing per-key
    # unit knowledge.
    v = header.get(key)
    if v is None:
        return None
    try:
        return float(str(v).split()[0])
    except ValueError:
        return None


# NanoScope length units, in nm; "~m" is how NanoScope writes µm.
_SPM_LENGTH_UNITS_NM = {
    "pm": 1e-3,
    "nm": 1.0,
    "~m": 1e3,
    "um": 1e3,
    "\u00b5m": 1e3,
    "mm": 1e6,
}


def _length_nm(value) -> tuple[list[float], float | None]:
    """
    Split a NanoScope length such as ``1 1 ~m`` or ``500 nm`` into numbers and nm.

    Returns the leading numbers and the size of the unit in nm (None if the unit
    is missing or not a known length unit).
    """
    tokens = str(value or "").split()
    numbers = []
    for token in tokens:
        try:
            numbers.append(float(token))
        except ValueError:
            break
    unit = tokens[len(numbers)] if len(tokens) > len(numbers) else None
    return numbers, _SPM_LENGTH_UNITS_NM.get(unit)


def _aspect_ratio(value) -> float | None:
    """
    Return a NanoScope ``Aspect Ratio`` as the fast length divided by the slow length.

    Two forms are written: ``M:N`` (for example ``2:1`` or ``256:1``), and a bare
    number v, which is log2(fast/slow), so the ratio is 2**v (for example
    ``2.47644`` for 512 samples by 92 lines with square pixels). Gwyddion's
    importer reads the bare form the same way, and it matched the stored image
    in every open file checked (Dec 2026).

    Returns None if the value is missing or cannot be read.
    """
    text = str(value or "").strip()
    try:
        if ":" in text:
            fast_part, slow_part = (float(part) for part in text.split(":", 1))
            ratio = fast_part / slow_part
        else:
            ratio = 2.0 ** float(text)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return ratio if 0 < ratio < float("inf") else None


def _header_int(header: dict, key: str) -> int:
    """Return a header value as an int, or 0 if it is missing or not a number."""
    try:
        return int(float(header.get(key)))
    except (TypeError, ValueError):
        return 0


def _slow_axis_pixel_size(header: dict, n_lines: int) -> float | None:
    """
    Return the pixel size along the slow-scan (Y) axis, in nm.

    In NanoScope files ``Scan Size`` is the fast-axis length; ``Lines`` and
    ``Samps/line`` set only the numbers of pixels, so pixels can be non-square.
    The header has a scan section (what was set) and a section per stored image
    (what was saved), and :func:`parse_spm_header` keeps the last value of each
    key, so ``Aspect Ratio``, ``Scan Size`` and ``Number of lines`` come from an
    image section and ``Lines`` and ``Slow Axis Size`` from the scan section.

    1. If ``Slow Axis Size`` is present (newer NanoScope versions), it is the
       slow length of the whole scan, so Y = Slow Axis Size / ``Lines``.
    2. Otherwise the image section's ``Aspect Ratio`` is the fast length divided
       by the slow length of the stored image, so Y = (Scan Size / Aspect Ratio)
       / ``Number of lines``. This also sizes "Capture Now" images, which store
       fewer lines: NanoScope rewrites the image's aspect ratio for the lines it
       kept (for example ``256:1`` for 2 lines of 512 samples). The image's
       ``Scan Size`` often has a second value, but NanoScope writes the fast
       length there again when the aspect ratio is not 1:1 (as Gwyddion's
       importer notes), so it is used only if it agrees within 1%.
    3. With no aspect ratio, the second ``Scan Size`` value is the slow length.

    ``Lines`` or ``Number of lines`` fall back to ``n_lines`` when missing.

    Parameters
    ----------
    header : dict
        The file's header, from :func:`parse_spm_header`.
    n_lines : int
        Number of lines (image rows) stored for the channel loaded.

    Returns
    -------
    float or None
        The Y pixel size, or None if it cannot be worked out (no usable scan
        size or unit, or no slow length). None means the pixel size is treated
        as square, as before.
    """
    if not n_lines:
        return None
    lengths, unit_nm = _length_nm(header.get("Scan Size"))
    if not lengths or unit_nm is None or lengths[0] <= 0:
        return None
    fast_nm = lengths[0] * unit_nm
    second_scan_size_nm = lengths[1] * unit_nm if len(lengths) >= 2 else None

    slow_axis_lengths, slow_axis_unit_nm = _length_nm(header.get("Slow Axis Size"))

    # Case 1: Slow Axis Size is present (newer NanoScope versions).
    # Use it to get the slow length.
    if slow_axis_lengths and slow_axis_unit_nm is not None:
        lines_set = _header_int(header, "Lines") or n_lines
        return slow_axis_lengths[0] * slow_axis_unit_nm / lines_set

    lines_stored = _header_int(header, "Number of lines") or n_lines
    aspect_text = header.get("Aspect Ratio")
    aspect = _aspect_ratio(aspect_text)

    # Case 2: Aspect Ratio is present (image section). Use it to get the slow length.
    if aspect is not None:
        return fast_nm / aspect / lines_stored

    # Case 3: No Aspect Ratio. Use the second Scan Size value (if present) to get the
    # slow length.
    if (
        aspect_text is None
        and second_scan_size_nm is not None
        and second_scan_size_nm > 0
    ):
        return second_scan_size_nm / lines_stored
    return None


def _parse_spm_date(s):
    """
    Parse a NanoScope ``Date`` string to a naive local datetime, or None.

    NanoScope writes wall-clock time on the acquisition PC, e.g.
    ``'04:38:14 PM Fri Sep 11 2026'``: 12-hour clock with AM/PM, then a day
    abbreviation, month, day, year. No timezone, no sub-second component.
    """
    if s is None:
        return None
    try:
        return datetime.strptime(str(s).strip(), "%I:%M:%S %p %a %b %d %Y")
    except ValueError:
        return None


def _read_spm_header_fields(fpath):
    """
    Read the timing/direction fields this reader cares about from one .spm file.

    Returns
    -------
    tuple[float | None, datetime | None, str | None]
        ``(relative_frame_time_s, start_datetime, scan_direction)``. Any element may be
        ``None`` if the corresponding field is absent or unparseable — the
        caller decides how to fall back.

    Notes
    -----
    ``Frame direction`` is the *actual* direction of this frame (per-file), not
    the *setting* (``Capture direction``, which is what the operator asked for).
    Use ``Frame direction`` for motion: in default "capture both" mode it's
    what alternates across the sequence.
    """
    h = parse_spm_header(fpath)
    rel_t = _first_float(h, "Relative frame time")
    start = _parse_spm_date(h.get("Date"))
    fd = h.get("Frame direction")
    # Map NanoScope's 'Up'/'Down' to playNano's convention across readers.
    motion = (
        None
        if fd is None
        else {"Down": "topDown", "Up": "bottomUp"}.get(fd.strip(), fd.strip())
    )
    return rel_t, start, motion


def load_spm_folder(folder_path: Path | str, channel: str) -> AFMImageStack:
    """
    Load a folder of NanoScope ``.spm`` files as one stack.

    Parameters
    ----------
    folder_path : str or pathlib.Path
        Folder of frame files: ``.spm`` or numbered ``.001``, ``.002`` ...
        files. See Notes for the frame order.
    channel : str
        Channel to load, for example ``"Height"``, ``"ZSensor"`` or
        ``"Height Sensor"``.

    Returns
    -------
    AFMImageStack
        The stack. ``pixel_size_nm`` is the first frame's; each
        ``frame_metadata`` entry holds ``timestamp`` (s from the first frame),
        ``frame_pixel_size_nm`` (X), ``frame_pixel_size_y_nm`` (Y),
        ``line_rate``, ``frame_duration_s``,
        ``start_epoch_ms`` and ``scan_direction``. The last frame's
        ``frame_duration_s`` is None when ``Relative frame time`` is used,
        because there is no next frame to measure to. See the module
        description for where the times come from.

    Raises
    ------
    ValueError
        If ``folder_path`` is not a folder, the first file has no
        ``Scan Rate``, or the frames differ in shape.
    FileNotFoundError
        If the folder has no ``.spm`` or numbered files.

    Notes
    -----
    NanoScope names each capture ``<name>.0_<capture number>.spm``, for
    example ``sample_1.0_00004.spm``, ``sample_1.0_00005.spm``.
    Older versions use a numbered extension instead, for example
    ``sample_1.001``, ``sample_1.002``. Every matching file in the folder is
    loaded as one stack, so the folder should hold a single series.

    The files do not record a frame index, so frames are put in acquisition
    order like this:

    1. If every file has a recorded time and no two are equal, by time.
    2. Otherwise by file name, with numbers compared as numbers
       (``.0_00009.spm`` before ``.0_00010.spm`` and ``frame_2`` before
       ``frame_10``). Gaps in the capture numbers are allowed.

    A warning is logged when the time order differs from the name order.
    ``stack.acquisition["frame_order"]`` records which rule was used
    (``"acquisition_time"`` or ``"file_name"``) and
    ``stack.acquisition["frame_order_source"]`` the time field, if any.
    The time is ``Relative frame time`` if every file has it, otherwise
    ``Date``, which has one-second precision, so frames recorded within the
    same second fall back to name order. The capture numbers in the names are
    assigned by NanoScope as files are saved, so name order normally matches
    time order.

    ``Date`` is local time with one-second precision, but it is stored as if
    it were UTC, so ``start_epoch_ms`` can be off by the time zone offset. Use
    it for records, not to align recordings to better than a second.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a directory.")

    # NanoScope writes .spm or numeric extensions like .001/.002/…
    spm_files = sorted(
        (
            f
            for f in folder.iterdir()
            if f.is_file()
            and (
                f.suffix.lower() == ".spm"
                or (f.suffix[1:].isdigit() and len(f.suffix) == 4)
            )
        ),
        key=natural_sort_key,
    )
    if not spm_files:
        raise FileNotFoundError(f"No .spm files found in {folder}.")
    logger.info(f"Found {len(spm_files)} .spm files.")

    # --- Per-file header fields for timing/direction, read ONCE ---
    rel_ts, starts, motions = zip(
        *[_read_spm_header_fields(fp) for fp in spm_files], strict=False
    )

    # --- Frame order: by recorded time if usable, else by name ---
    if all(t is not None for t in rel_ts):
        order, frame_order = order_frame_files(spm_files, rel_ts, "Relative frame time")
        order_source = "Relative frame time" if frame_order != "file_name" else None
    else:
        order, frame_order = order_frame_files(spm_files, starts, "Date")
        order_source = "Date" if frame_order != "file_name" else None
    spm_files = [spm_files[i] for i in order]
    rel_ts = tuple(rel_ts[i] for i in order)
    starts = tuple(starts[i] for i in order)
    motions = tuple(motions[i] for i in order)

    # --- Shape, dtype, and the fallback line rate from the first file ---
    first_img, first_pixel_size_nm, _ = unpack_afmreader_result(
        spm.load_spm(spm_files[0], channel)
    )
    height_px, width_px = first_img.shape
    dtype = first_img.dtype
    num_frames = len(spm_files)
    image_stack = np.empty((num_frames, height_px, width_px), dtype=dtype)

    first_header = parse_spm_header(spm_files[0])
    try:
        line_rate = float(first_header.get("Scan Rate"))
    except (TypeError, ValueError):
        line_rate = None
    lines_per_frame = height_px
    if line_rate is None or lines_per_frame is None:
        raise ValueError(
            f"Missing data: line_rate={line_rate}, lines_per_frame={lines_per_frame}"
        )
    # Synthetic per-frame interval, used only as the fallback below.
    frame_interval = lines_per_frame / line_rate

    # Real per-frame timing when every file has 'Relative frame time'.
    # Otherwise fall back to the synth interval for the whole stack — mixing
    # real and synth values within one stack would silently produce a
    # misleading timeline.
    if all(t is not None for t in rel_ts):
        t0 = rel_ts[0]
        timestamps = np.array([t - t0 for t in rel_ts])
        if len(rel_ts) > 1:
            diffs = np.diff(rel_ts).astype(float)
            # No frame N+1 to measure against, so the last frame's duration is unknown.
            durations = np.concatenate([diffs, [np.nan]])
        else:
            durations = np.array([np.nan])
    elif order_source == "Date":
        # Every file has a distinct Date (that is why frames were ordered by
        # it), so it gives real gaps between captures, to the nearest second.
        logger.warning(
            "Some .spm files missing 'Relative frame time'; frame times taken "
            "from 'Date' (one-second precision)."
        )
        timestamps = np.array([(dt - starts[0]).total_seconds() for dt in starts])
        durations = np.full(num_frames, frame_interval)
    else:
        logger.warning(
            "Some .spm files missing 'Relative frame time' and 'Date' is missing "
            "or repeated; frame times set from lines / 'Scan Rate'."
        )
        timestamps = np.arange(num_frames) * frame_interval
        durations = np.full(num_frames, frame_interval)

    def _epoch_ms(dt):
        """
        Convert naive local datetime -> UTC epoch ms.

        This is approximate: assumes UTC, second precision.
        """
        return (
            None
            if dt is None
            else int(dt.replace(tzinfo=timezone.utc).timestamp() * 1000)
        )

    # --- Per-frame loop: pixels + metadata ---
    frame_metadata = []
    for i, fpath in enumerate(spm_files):
        logger.debug(f"Loading {fpath.name}")
        img, px_size_nm, _ = unpack_afmreader_result(spm.load_spm(fpath, channel))
        if img.shape != (height_px, width_px):
            raise ValueError(f"Inconsistent image shape in {fpath}")
        image_stack[i] = img
        pixel_size_y_nm = _slow_axis_pixel_size(parse_spm_header(fpath), height_px)

        # NaN durations -> None so metadata stays clean (consumers tolerate None).
        dur = durations[i]
        frame_duration_s = None if not np.isfinite(dur) else float(dur)

        frame_metadata.append(
            build_frame_metadata(
                timestamp=float(timestamps[i]),
                frame_pixel_size_nm=px_size_nm,
                frame_pixel_size_y_nm=pixel_size_y_nm,
                line_rate=line_rate,
                frame_duration_s=frame_duration_s,
                start_epoch_ms=_epoch_ms(starts[i]),
                scan_direction=motions[i],
            )
        )

    logger.debug(f"Loaded {num_frames} frames with shape {image_stack.shape}.")
    afm = AFMImageStack(
        data=image_stack,
        pixel_size_nm=first_pixel_size_nm,
        channel=channel,
        file_path=str(folder),
        frame_metadata=frame_metadata,
    )
    afm.acquisition["frame_order"] = frame_order
    afm.acquisition["frame_order_source"] = order_source
    return afm
