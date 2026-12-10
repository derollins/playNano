"""
2D filters for flattening and smoothing AFM frames.

Each filter takes one frame as a 2D :class:`numpy.ndarray` and returns the
result; the input is not changed. The
:class:`~playnano.processing.pipeline.ProcessingPipeline` applies them to every
frame of a stack. Masked versions of the flattening filters are in
:mod:`playnano.processing.masked_filters`.
"""

import logging
import warnings

import numpy as np
from scipy import ndimage

from playnano.utils.decorators import uses_frame_metadata, versioned_filter

logger = logging.getLogger(__name__)


def _scaled_axis(n: int) -> np.ndarray:
    """Return ``n`` evenly spaced coordinates from -1 to 1 (0 if ``n`` is 1)."""
    return np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)


def _fit_polynomial_surface(
    data: np.ndarray, order: int, fit_mask: np.ndarray | None = None
) -> np.ndarray:
    """
    Fit a 2D polynomial surface by least squares and return it for every pixel.

    The surface has every term ``x**i * y**j`` with ``i + j <= order``, so
    ``order=1`` is a plane. Shared by the plane and polynomial filters in this
    module and in :mod:`playnano.processing.masked_filters`.

    Parameters
    ----------
    data : np.ndarray
        2D image.
    order : int
        Total polynomial order (1 for a plane).
    fit_mask : np.ndarray of bool, optional
        Pixels to fit to (True = use). By default all pixels are used.

    Returns
    -------
    np.ndarray
        The fitted surface, float64, same shape as ``data``.

    Raises
    ------
    ValueError
        If fewer usable pixels remain than the polynomial has terms.
    RuntimeError
        If the least-squares fit fails.

    Notes
    -----
    x and y are scaled to [-1, 1] before the terms are built. With raw pixel
    indices, high powers span many orders of magnitude (1023**6 is about
    1e18), and the solver silently drops terms, so high orders on large frames
    fitted badly. Pixels that are NaN or infinite are left out of the fit, so
    their value in the output of the calling filter stays NaN or infinite.

    Used by ``remove_plane``, ``polynomial_flatten``, ``remove_plane_masked``
    and ``polynomial_flatten_masked``: a change that alters this function's
    results must also bump each of their versions (see ``CONTRIBUTING.md``).
    """
    z = np.asarray(data, dtype=np.float64)
    # Only use finite pixels
    use = np.isfinite(z)

    if fit_mask is not None:
        use &= fit_mask

    n_terms = (order + 1) * (order + 2) // 2
    n_use = int(np.count_nonzero(use))
    if n_use < n_terms:
        raise ValueError(
            f"Not enough usable pixels to fit a polynomial of order {order}: "
            f"{n_use} found, at least {n_terms} needed. Masked pixels and pixels "
            "that are NaN or infinite are not used."
        )

    h, w = z.shape
    X, Y = np.meshgrid(_scaled_axis(w), _scaled_axis(h))
    powers = [(i, total - i) for total in range(order + 1) for i in range(total + 1)]
    terms = [X**i * Y**j for i, j in powers]

    A = np.stack([t[use] for t in terms], axis=1)
    try:
        coeff, _, _, _ = np.linalg.lstsq(A, z[use], rcond=None)
    except np.linalg.LinAlgError as e:
        raise RuntimeError(f"Least squares fitting failed: {e}") from e

    surface = np.zeros_like(z)
    for c, t in zip(coeff, terms, strict=True):
        surface += c * t
    return surface


@versioned_filter("0.1.1")
def row_median_align(data: np.ndarray) -> np.ndarray:
    """
    Subtract the median of each row from that row to remove horizontal banding.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.

    Returns
    -------
    numpy.ndarray
        Row-aligned image, as float64.

    Notes
    -----
    Each median is taken over the row's finite pixels, so NaN padding from
    alignment does not affect it; NaN and infinite pixels stay NaN or infinite,
    and a row with no finite pixels is left unchanged. Version 0.1.1 adds this;
    before, one NaN pixel made its whole row NaN.
    """
    img = data.astype(np.float64)
    with warnings.catch_warnings():
        # A row with no finite pixels gives NaN and an "All-NaN slice" warning;
        # such rows are left unchanged (median 0).
        warnings.simplefilter("ignore", RuntimeWarning)
        medians = np.nanmedian(np.where(np.isfinite(img), img, np.nan), axis=1)
    return img - np.nan_to_num(medians, nan=0.0)[:, np.newaxis]


@versioned_filter("0.1.1")
def remove_plane(data: np.ndarray) -> np.ndarray:
    """
    Fit a plane to the image by least squares and subtract it.

    The plane ``z = a*x + b*y + c`` removes the overall tilt of the frame.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.

    Returns
    -------
    numpy.ndarray
        Image with the plane removed, as float64.

    Raises
    ------
    ValueError
        If fewer than 3 pixels are finite.

    Notes
    -----
    NaN and infinite pixels are left out of the fit and stay NaN or infinite
    in the output. Version 0.1.1 fits with NumPy instead of scikit-learn
    (same result) and handles NaN pixels instead of raising.
    """
    z = np.asarray(data, dtype=np.float64)
    return z - _fit_polynomial_surface(z, order=1)


@versioned_filter("0.2.0")
def polynomial_flatten(data: np.ndarray, order: int = 2) -> np.ndarray:
    """
    Fit a 2D polynomial surface to the image and subtract it.

    Removes tilt (order 1) and curvature (order 2 and above) from the frame.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    order : int, optional
        Total order of the polynomial: 1 is a plane, 2 is quadratic. Default is 2.

    Returns
    -------
    numpy.ndarray
        Image with the polynomial background removed, as float64.

    Raises
    ------
    ValueError
        If ``data`` is not a 2D array, if ``order`` is not a positive integer,
        or if fewer pixels are finite than the polynomial has terms
        (``(order + 1) * (order + 2) / 2``).
    RuntimeError
        If the least-squares fit fails.

    Notes
    -----
    NaN and infinite pixels are left out of the fit and stay NaN or infinite
    in the output. Version 0.2.0 scales x and y to [-1, 1] before fitting, so
    orders of 3 and above fit correctly on large frames; before, terms were
    silently dropped and the background was not fully removed.
    """
    # Validate input shape and type
    if not isinstance(data, np.ndarray) or data.ndim != 2:
        raise ValueError("Input data must be a 2D NumPy array.")
    if not isinstance(order, int) or order < 1:
        raise ValueError("Polynomial order must be a positive integer.")

    z = data.astype(np.float64)
    return z - _fit_polynomial_surface(z, order)


@versioned_filter("0.2.1")
def zero_mean(data: np.ndarray) -> np.ndarray:
    """
    Subtract the mean height of the image so it is centred on zero.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.

    Returns
    -------
    numpy.ndarray
        Zero-mean image, as float64.

    See Also
    --------
    playnano.processing.masked_filters.zero_mean_masked :
        The same, with the mean taken over background pixels only.

    Notes
    -----
    The mean is taken over finite pixels, so NaN padding from alignment does
    not affect it; NaN and infinite pixels stay NaN or infinite. Version 0.2.1
    adds this; before, one NaN pixel made the whole frame NaN.
    """
    img = data.astype(np.float64)
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return img
    mean_val = finite.mean()
    logger.debug(f"Mean value calculated: {mean_val}. Subtracting.")
    return img - mean_val


@versioned_filter("0.1.1")
def zero_median(data: np.ndarray) -> np.ndarray:
    """
    Subtract the median height of the image so it is centred on zero.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.

    Returns
    -------
    numpy.ndarray
        Zero-median image, as float64.

    See Also
    --------
    playnano.processing.masked_filters.zero_median_masked :
        The same, with the median taken over background pixels only.

    Notes
    -----
    The median is taken over finite pixels, so NaN padding from alignment does
    not affect it; NaN and infinite pixels stay NaN or infinite. Version 0.1.1
    adds this; before, one NaN pixel made the whole frame NaN.
    """
    img = data.astype(np.float64)
    finite = img[np.isfinite(img)]
    if finite.size == 0:
        return img
    return img - np.median(finite)


@versioned_filter("0.1.1")
def gaussian_filter(data: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Smooth the image with a Gaussian filter to reduce high-frequency noise.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    sigma : float, optional
        Standard deviation of the Gaussian kernel, in pixels. Default is 1.0.

    Returns
    -------
    numpy.ndarray
        Smoothed image, with the same dtype as ``data``.

    See Also
    --------
    scipy.ndimage.gaussian_filter : The function used.
    gaussian_nm : The same filter with its width in nanometres.

    Notes
    -----
    Also called by ``gaussian_nm``: bump its version when this function's
    results change.

    NaN and infinite pixels stay NaN or infinite, and do not spread:

    - If they form bands around a fully finite rectangle, as NaN padding from
      alignment does, the rectangle is smoothed on its own, so the result is
      the same as smoothing the frame cropped to that rectangle.
    - Otherwise each finite pixel is smoothed using only its finite neighbours
      (normalised convolution: the image, with those pixels set to 0, and a map
      of the finite pixels are both smoothed, and the first is divided by the
      second).

    Images without NaN or infinite pixels give the same result as before.
    Version 0.1.1 adds this; before, NaN spread by about ``4 * sigma`` pixels.
    """
    valid = np.isfinite(data)
    # All valid pixels case
    if valid.all():
        return ndimage.gaussian_filter(data, sigma=sigma)
    # No valid pixels case
    if not valid.any():
        return data.copy()

    # Smallest rectangle (bounding box) that contains every valid pixel (the data)
    rows = np.flatnonzero(valid.any(axis=1))
    cols = np.flatnonzero(valid.any(axis=0))
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))

    # If the valid pixels form a rectangle, smooth only that rectangle
    if valid[box].all():
        out = data.copy()
        out[box] = ndimage.gaussian_filter(data[box], sigma=sigma)
        return out

    # Otherwise there are NaN pixels inside the box (e.g. isolated NaN pixels):
    # smooth with normalised convolution, which averages only finite neighbours.
    z = np.asarray(data, dtype=np.float64)
    smoothed = ndimage.gaussian_filter(np.where(valid, z, 0.0), sigma=sigma)
    weight = ndimage.gaussian_filter(valid.astype(np.float64), sigma=sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(valid, smoothed / weight, z)
    return out.astype(data.dtype, copy=False)


@versioned_filter("0.1.0")
def vertical_flip(data: np.ndarray) -> np.ndarray:
    """
    Flip the image vertically, reversing the order of the rows.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.

    Returns
    -------
    numpy.ndarray
        Flipped image (a view of ``data``).
    """
    return np.flipud(data)


@versioned_filter("0.1.0")
@uses_frame_metadata("frame_pixel_size_nm")
def gaussian_nm(
    data: np.ndarray, frame_metadata: dict | None = None, sigma_nm: float = 2.0
) -> np.ndarray:
    """
    Smooth the image with a Gaussian filter whose width is in nanometres.

    Like :func:`gaussian_filter`, but ``sigma_nm`` is converted to pixels with
    each frame's own pixel size, so the smoothing covers the same distance on
    the surface when the pixel size changes during a recording. With
    non-square pixels, X and Y are converted separately.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    frame_metadata : dict, optional
        The frame's metadata, passed by the processing pipeline; it cannot be
        set as a step parameter. ``frame_pixel_size_nm`` (X) is needed;
        ``frame_pixel_size_y_nm`` is used for Y if present, otherwise X.
    sigma_nm : float, optional
        Standard deviation of the Gaussian kernel, in nm. Default is 2.0.

    Returns
    -------
    numpy.ndarray
        Smoothed image, with the same dtype as ``data``.

    Raises
    ------
    ValueError
        If ``sigma_nm`` is negative, or the frame's metadata has no positive
        ``frame_pixel_size_nm``.

    See Also
    --------
    gaussian_filter : Does the smoothing; NaN pixels are handled as there.

    Examples
    --------
    >>> frame = np.zeros((5, 5))
    >>> frame[2, 2] = 1.0
    >>> smoothed = gaussian_nm(frame, {"frame_pixel_size_nm": 2.0}, sigma_nm=2.0)
    >>> bool(np.isclose(smoothed.sum(), 1.0, atol=0.05))
    True
    """
    if sigma_nm < 0:
        raise ValueError(f"sigma_nm must be 0 or more, not {sigma_nm}.")
    metadata = frame_metadata or {}
    pixel_size_x_nm = metadata.get("frame_pixel_size_nm")
    if pixel_size_x_nm is None or not pixel_size_x_nm > 0:
        raise ValueError(
            "gaussian_nm needs the frame's pixel size (frame_pixel_size_nm in its "
            f"metadata), but it is {pixel_size_x_nm!r}."
        )
    pixel_size_y_nm = metadata.get("frame_pixel_size_y_nm") or pixel_size_x_nm
    # Axis 0 is rows (Y), axis 1 is columns (X).
    sigma_px = (sigma_nm / pixel_size_y_nm, sigma_nm / pixel_size_x_nm)
    return gaussian_filter(data, sigma=sigma_px)


@versioned_filter("0.1.0")
@uses_frame_metadata("no_data_value")
def no_data_to_nan(data: np.ndarray, frame_metadata: dict | None = None) -> np.ndarray:
    """
    Set the pixels the file marks as having no data to NaN.

    Some files mark pixels without valid data with a placeholder value: JPK
    files, for example, for the lines not scanned when a recording is stopped
    partway through a frame, and for scattered pixels. The reader loads them
    as stored, which looks like a height that was never measured, and records
    in each frame's metadata how many there are (``no_data_pixels``) and the
    value they loaded as (``no_data_value``). This step sets exactly those
    pixels to NaN, which the other processing steps skip. Use it as the first
    step (stack edits may come before it), while the data still hold the
    loaded values.

    Parameters
    ----------
    data : numpy.ndarray
        2D AFM image.
    frame_metadata : dict, optional
        The frame's metadata, passed by the processing pipeline; it cannot be
        set as a step parameter. If it has no ``no_data_value``, the frame is
        returned unchanged.

    Returns
    -------
    numpy.ndarray
        A float copy of the image with the no-data pixels set to NaN.

    Raises
    ------
    ValueError
        If the number of pixels holding ``no_data_value`` is not the frame's
        ``no_data_pixels``: the data were changed by an earlier step, so the
        pixels can no longer be found.

    Examples
    --------
    >>> frame = np.array([[1.0, 2.0], [-436.0, -436.0]])
    >>> no_data_to_nan(frame, {"no_data_value": -436.0, "no_data_pixels": 2})
    array([[ 1.,  2.],
           [nan, nan]])
    """
    result = np.array(data, dtype=np.result_type(data, np.float32), copy=True)
    metadata = frame_metadata or {}
    no_data_value = metadata.get("no_data_value")
    if no_data_value is None:
        return result
    no_data = result == no_data_value
    expected = metadata.get("no_data_pixels")
    found = int(no_data.sum())
    if expected is not None and found != expected:
        raise ValueError(
            f"found {found} pixels with the no-data value {no_data_value:g}, but "
            f"the file marked {expected}. The data were changed by an earlier "
            "step; put no_data_to_nan first (only stack edits may come before "
            "it)."
        )
    result[no_data] = np.nan
    return result


def register_filters():
    """
    Return the built-in 2D filters.

    Returns
    -------
    dict
        Maps each step name (str) to its function, for example
        ``"remove_plane"`` to :func:`remove_plane`.
    """
    return {
        "remove_plane": remove_plane,
        "row_median_align": row_median_align,
        "zero_mean": zero_mean,
        "zero_median": zero_median,
        "polynomial_flatten": polynomial_flatten,
        "gaussian_filter": gaussian_filter,
        "gaussian_nm": gaussian_nm,
        "vertical_flip": vertical_flip,
        "no_data_to_nan": no_data_to_nan,
    }
