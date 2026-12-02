"""
Put the files of a folder format (one file per frame) into acquisition order.

Neither ``.spm`` nor ``.jpk`` files record a frame index, so the order comes
from recorded acquisition times when every file has one, and otherwise from the
file names, with numbers compared as numbers (``frame_2`` before ``frame_10``).
Used by :mod:`~playnano.io.formats.read_spm_folder` and
:mod:`~playnano.io.formats.read_jpk_folder`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ORDER_BY_TIME = "acquisition_time"
ORDER_BY_NAME = "file_name"


def natural_sort_key(path: Path) -> list:
    """
    Return a sort key that compares the numbers in a file name as numbers.

    Parameters
    ----------
    path : pathlib.Path
        The file.

    Returns
    -------
    list
        The name split into text (lower case) and integers, so ``frame_2``
        sorts before ``frame_10`` and ``a.JPK`` next to ``a.jpk``.

    Examples
    --------
    >>> from pathlib import Path
    >>> names = ["frame_10.spm", "frame_2.spm", "frame_1.spm"]
    >>> [p.name for p in sorted(map(Path, names), key=natural_sort_key)]
    ['frame_1.spm', 'frame_2.spm', 'frame_10.spm']
    """
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def order_frame_files(
    files: Sequence[Path], times: Sequence[Any], time_source: str
) -> tuple[list[int], str]:
    """
    Choose the order of a folder's frame files.

    Parameters
    ----------
    files : sequence of pathlib.Path
        The files, already sorted with :func:`natural_sort_key`.
    times : sequence
        Each file's recorded acquisition time (any comparable type, such as
        float or datetime), or None where a file has none.
    time_source : str
        Name of the metadata field the times come from, for the warning, for
        example ``"StartDate"``.

    Returns
    -------
    order : list of int
        Indices into ``files`` in acquisition order.
    rule : {"acquisition_time", "file_name"}
        ``"acquisition_time"`` if every file has a time and no two are equal,
        so the frames are ordered by time; otherwise ``"file_name"`` and
        ``order`` keeps the order of ``files``.

    Notes
    -----
    If ordering by time gives a different order from the file names, a
    warning names the first file that moves. Uneven gaps between times are
    not checked: pauses during a recording are normal.
    """
    names = list(range(len(files)))
    usable = all(t is not None for t in times) and len(set(times)) == len(times)
    if not usable:
        return names, ORDER_BY_NAME

    order = sorted(names, key=lambda i: times[i])
    if order != names:
        pos = next(
            k for k, (a, b) in enumerate(zip(order, names, strict=True)) if a != b
        )
        logger.warning(
            "Frame files sorted by name are not in acquisition order (%s), so "
            "frames are ordered by time. Frame %d is '%s' by time but '%s' by name.",
            time_source,
            pos,
            files[order[pos]].name,
            files[pos].name,
        )
    return order, ORDER_BY_TIME
