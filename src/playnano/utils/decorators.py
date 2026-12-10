"""
Decorators and checks for processing step functions.

:func:`versioned_filter` gives a step a version number for provenance.
:func:`takes_frame_metadata` and :func:`uses_frame_metadata` are for filters
that read each frame's metadata.
"""

import inspect


def versioned_filter(version: str):
    """
    Add decorator to assign a version number to a filter or mask function.

    This adds a ``__version__`` attribute to the decorated function, which can
    be used for provenance tracking or documentation purposes.

    Parameters
    ----------
    version : str
        The version string to assign to the function, e.g., "1.0.0".

    Returns
    -------
    callable
        The decorated function with a ``__version__`` attribute.

    Examples
    --------
    >>> @versioned_filter("1.0.0")
    ... def gaussian_filter(frame, sigma=1.0):
    ...     ...
    >>> gaussian_filter.__version__
    '1.0.0'
    """

    def decorator(fn):
        fn.__version__ = version
        return fn

    return decorator


def takes_frame_metadata(fn: callable) -> bool:
    """
    Whether a filter takes each frame's metadata.

    A filter with a parameter called ``frame_metadata`` is passed a copy of
    the frame's entry in
    :attr:`playnano.afm_stack.AFMImageStack.frame_metadata` by the processing
    pipeline; the parameter cannot be set as a step parameter.

    Parameters
    ----------
    fn : callable
        The filter function.

    Returns
    -------
    bool
        True if ``fn`` has a ``frame_metadata`` parameter.
    """
    try:
        return "frame_metadata" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def uses_frame_metadata(*keys: str):
    """
    Declare which frame metadata keys a filter reads.

    Optional, for filters with a ``frame_metadata`` parameter (see
    :func:`takes_frame_metadata`). Before running the filter, the pipeline
    warns if any frame's metadata lacks one of ``keys``, for example after
    reloading a format that does not keep it. Without this decorator the
    filter still gets the metadata, but nothing is checked.

    Parameters
    ----------
    *keys : str
        The keys the filter reads from ``frame_metadata``, for example
        ``"frame_pixel_size_nm"``.

    Returns
    -------
    callable
        A decorator that stores ``keys`` on the function as
        ``frame_metadata_keys``.

    Raises
    ------
    TypeError
        If the decorated function has no ``frame_metadata`` parameter.

    Examples
    --------
    >>> @uses_frame_metadata("frame_pixel_size_nm")
    ... def smooth_nm(frame, frame_metadata=None, sigma_nm=2.0):
    ...     return frame
    >>> smooth_nm.frame_metadata_keys
    ('frame_pixel_size_nm',)
    """

    def decorator(fn):
        if not takes_frame_metadata(fn):
            raise TypeError(
                f"{getattr(fn, '__name__', fn)!r} has no frame_metadata "
                "parameter, so it is not given the frame metadata."
            )
        fn.frame_metadata_keys = tuple(keys)
        return fn

    return decorator
