"""
Functions that make boolean masks of features in 2D AFM frames.

Each function takes a frame and returns a boolean array of the same shape, in
which True marks foreground (features) and False marks background. In a
:class:`~playnano.processing.pipeline.ProcessingPipeline`, masks made one after
another are combined with logical OR until a ``clear`` step. Masked filters
(:mod:`playnano.processing.masked_filters`) use the mask to leave features out
of background fits.
"""

import logging

import numpy as np
from scipy import ndimage

from playnano.utils.versioning import versioned_filter

logger = logging.getLogger(__name__)


@versioned_filter("0.1.0")
def mask_threshold(data: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """
    Mask pixels higher than a threshold.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    threshold : float, optional
        Height threshold, in the units of ``data`` (usually nm). Default is 0.0.

    Returns
    -------
    numpy.ndarray
        Boolean mask, True where ``data > threshold``. NaN and infinite pixels
        are False.
    """
    return (data > threshold) & np.isfinite(data)


@versioned_filter("0.1.0")
def mask_below_threshold(data: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """
    Mask pixels lower than a threshold.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    threshold : float, optional
        Height threshold, in the units of ``data`` (usually nm). Default is 0.0.

    Returns
    -------
    numpy.ndarray
        Boolean mask, True where ``data < threshold``. NaN and infinite pixels
        are False.
    """
    return (data < threshold) & np.isfinite(data)


@versioned_filter("0.1.1")
def mask_mean_offset(data: np.ndarray, factor: float = 1.0) -> np.ndarray:
    """
    Mask pixels more than ``factor`` standard deviations above the mean.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    factor : float, optional
        Number of standard deviations above the image mean at which pixels are
        masked. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        Boolean mask, True where ``data - mean(data) > factor * std(data)``.
        NaN and infinite pixels are False.

    Notes
    -----
    The mean and standard deviation are taken over finite pixels. Version
    0.1.1 adds this; before, one NaN pixel gave an empty mask.
    """
    finite = np.isfinite(data)
    if not finite.any():
        return np.zeros(data.shape, dtype=bool)
    values = data[finite]
    with np.errstate(invalid="ignore"):
        above = (data - values.mean()) > factor * values.std()
    return above & finite


@versioned_filter("0.2.0")
def mask_morphological(
    data: np.ndarray, threshold: float = 0.0, structure_size: int = 3
) -> np.ndarray:
    """
    Mask pixels far from zero, then close small gaps with binary closing.

    Unlike :func:`mask_threshold`, this uses the absolute height, so both
    features above ``threshold`` and holes below ``-threshold`` are masked.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image, normally already flattened so the background is near zero.
    threshold : float, optional
        Pixels with ``abs(data) > threshold`` are masked before closing. Default
        is 0.0, which masks every pixel that is not exactly zero.
    structure_size : int, optional
        Side length, in pixels, of the square structuring element used for
        closing. Default is 3.

    Returns
    -------
    numpy.ndarray
        Boolean mask after closing. NaN and infinite pixels are False.

    See Also
    --------
    scipy.ndimage.binary_closing : The closing operation used.

    Notes
    -----
    The image edges are extended before closing and trimmed afterwards, so
    features touching the edge are not eroded. Version 0.2.0 adds this and
    keeps NaN pixels out of the mask; before, closing removed a border about
    ``structure_size`` pixels wide (an all-foreground 8 x 8 frame kept 36 of
    64 pixels).
    """
    finite = np.isfinite(data)
    with np.errstate(invalid="ignore"):
        binary = (np.abs(data) > threshold) & finite
    structure = np.ones((structure_size, structure_size), dtype=bool)
    pad = structure_size
    closed = ndimage.binary_closing(
        np.pad(binary, pad, mode="edge"), structure=structure
    )[pad:-pad, pad:-pad]
    return closed & finite


@versioned_filter("0.1.1")
def mask_adaptive(
    data: np.ndarray, block_size: int = 15, offset: float = 0.0
) -> np.ndarray:
    """
    Mask pixels above the mean of their local block.

    The image is divided into non-overlapping square blocks of ``block_size``
    pixels, starting at the first row and column that contain finite pixels
    (blocks are smaller at the right and bottom edges), and each pixel is
    compared with the mean of the finite pixels of its own block.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    block_size : int, optional
        Side length of each block, in pixels. Default is 15.
    offset : float, optional
        Added to each block mean before comparing, in the units of ``data``.
        Default is 0.0.

    Returns
    -------
    numpy.ndarray
        Boolean mask, True where a pixel is greater than its block mean plus
        ``offset``. NaN and infinite pixels are False.

    Notes
    -----
    Starting the blocks at the finite data, not at the frame's corner, means
    NaN padding from alignment does not move them: a padded frame gives the
    same mask as the frame cropped to its finite pixels. Frames without NaN
    rows or columns at the top or left give the same mask as before.

    Version 0.1.1 adds this, and takes block means over finite pixels; before,
    a block containing one NaN pixel was left out of the mask entirely.
    """
    mask = np.zeros_like(data, dtype=bool)
    finite = np.isfinite(data)
    if not finite.any():
        return mask
    # Smallest rectangle (bounding box) that contains every finite pixel; the
    # blocks start at its top-left corner. Written out here rather than shared
    # with gaussian_filter, so this function's version covers all its code.
    rows = np.flatnonzero(finite.any(axis=1))
    cols = np.flatnonzero(finite.any(axis=0))
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    for i in range(r0, r1, block_size):
        for j in range(c0, c1, block_size):
            block = data[i : i + block_size, j : j + block_size]
            use = finite[i : i + block_size, j : j + block_size]
            if not use.any():
                continue
            local_mean = block[use].mean()
            with np.errstate(invalid="ignore"):
                mask_block = (block > (local_mean + offset)) & use
            mask[i : i + block_size, j : j + block_size] = mask_block
    return mask


def register_masking():
    """
    Return the built-in mask functions.

    Returns
    -------
    dict
        Maps each step name (str) to its function, for example
        ``"mask_threshold"`` to :func:`mask_threshold`.
    """
    return {
        "mask_threshold": mask_threshold,
        "mask_below_threshold": mask_below_threshold,
        "mask_mean_offset": mask_mean_offset,
        "mask_morphological": mask_morphological,
        "mask_adaptive": mask_adaptive,
    }
