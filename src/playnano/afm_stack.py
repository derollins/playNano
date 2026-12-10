"""
The :class:`AFMImageStack` class, which holds an AFM video and everything done to it.

The module also builds the lookup tables of built-in steps that the processing
pipeline uses: ``FILTER_MAP``,
``MASK_MAP``, ``MASK_FILTERS_MAP``, ``VIDEO_FILTER_MAP`` and ``STACK_EDIT_MAP``.
"""

from __future__ import annotations

import json
import logging
import os
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from playnano.errors import ProcessingError
from playnano.processing import (
    filters,
    mask_generators,
    masked_filters,
    stack_edit,
    video_processing,
)
from playnano.utils.decorators import takes_frame_metadata
from playnano.utils.io_utils import FRAME_METADATA_KEYS
from playnano.utils.time_utils import normalise_timestamps

# Built-in filters and mask dictionaries
FILTER_MAP = filters.register_filters()
MASK_MAP = mask_generators.register_masking()
MASK_FILTERS_MAP = masked_filters.register_mask_filters()
VIDEO_FILTER_MAP = video_processing.register_video_processing()
STACK_EDIT_MAP = stack_edit.register_stack_edit_processing()

logger = logging.getLogger(__name__)


def masked_variant(step_name: str, mask: np.ndarray | None) -> callable | None:
    """
    Return the masked version of a filter if it will be used, else None.

    A filter step uses its masked version (from
    :mod:`playnano.processing.masked_filters`) when a mask is active and the
    filter has one; otherwise the filter runs on the whole frame.

    Parameters
    ----------
    step_name : str
        The filter's step name, for example ``"polynomial_flatten"``.
    mask : numpy.ndarray or None
        The active mask, or None.

    Returns
    -------
    callable or None
        The masked function, or None if the unmasked filter runs.
    """
    if mask is None:
        return None
    return MASK_FILTERS_MAP.get(step_name)


def _checked_frame_output(
    out, shape: tuple[int, int], label: str, i: int, *, mask: bool = False
) -> np.ndarray:
    """
    Check a per-frame step's output for frame ``i`` and return it as an array.

    Per-frame steps (2D filters, filter plugins and masks) must return a NumPy
    array with the same shape as the frame they were given. Output that
    :func:`numpy.asarray` converts to such an array (for example a nested list)
    is accepted and converted.

    Parameters
    ----------
    out : object
        What the step returned for frame ``i``.
    shape : tuple of int
        The frame's shape ``(H, W)``.
    label : str
        Description of the step for the error message, for example
        ``"Filter 'zero_mean'"``.
    i : int
        Frame index, for the error message.
    mask : bool, optional
        True for a mask step, whose output must be boolean. Filters must return
        numbers (bool, integer or float). Default is False.

    Returns
    -------
    numpy.ndarray
        ``out`` as an array.

    Raises
    ------
    playnano.errors.ProcessingError
        If ``out`` is None, cannot be converted to an array, has a different shape
        from the frame, or has the wrong type of values. Without this check a step
        returning ``None`` filled the frame with NaN (or False for a mask), and a
        single number filled the whole frame with that number.

    Notes
    -----
    Per-frame steps cannot change the frame size: every frame of a stack has the
    same shape, and a different size would also need a different pixel size.
    Steps that crop or resize frames are video processing steps, which receive
    and return the whole stack.
    """
    expected = (
        f"expected a NumPy {'boolean ' if mask else ''}array of shape {tuple(shape)}"
    )
    if out is None:
        raise ProcessingError(f"{label} returned None for frame {i}; {expected}.")
    try:
        arr = np.asarray(out)
    except (TypeError, ValueError) as e:
        raise ProcessingError(
            f"{label} returned {type(out).__name__} for frame {i}, which could not "
            f"be converted to a NumPy array ({e}); {expected}."
        ) from e
    if arr.shape != tuple(shape):
        hint = (
            " Per-frame steps cannot change the frame size; use a video processing "
            "step to crop or resize frames."
            if arr.ndim == 2
            else ""
        )
        raise ProcessingError(
            f"{label} returned an array of shape {arr.shape} for frame {i}; "
            f"{expected}.{hint}"
        )
    allowed = "b" if mask else "biuf"
    if arr.dtype.kind not in allowed:
        raise ProcessingError(
            f"{label} returned an array of {arr.dtype} for frame {i}; {expected} "
            f"of {'booleans' if mask else 'numbers'}."
        )
    return arr


def _first_frame_pixel_size(
    frame_metadata: list[dict[str, Any]], default_nm: float
) -> float:
    """
    Return the first frame's ``frame_pixel_size_nm``, or ``default_nm``.

    ``AFMImageStack.pixel_size_nm`` is the first frame's pixel size, so this is
    used to keep it right when frames are removed or a stack is sliced.
    """
    if frame_metadata and isinstance(frame_metadata[0], dict):
        pixel_size = frame_metadata[0].get("frame_pixel_size_nm")
        if pixel_size is not None and np.isfinite(pixel_size) and pixel_size > 0:
            return float(pixel_size)
    return float(default_nm)


class AFMImageStack:
    """
    An AFM video: frames, pixel size, per-frame metadata, results and provenance.

    Usually made by :meth:`load_data` or
    :func:`playnano.io.loader.load_afm_stack`, and changed by
    :class:`playnano.processing.pipeline.ProcessingPipeline` and
    :class:`playnano.analysis.pipeline.AnalysisPipeline`.

    Parameters
    ----------
    data : numpy.ndarray
        Frames, shape (n_frames, height, width), heights in nm. Stored as given,
        without copying.
    pixel_size_nm : int or float
        Pixel size in nm, used when a frame has no ``frame_pixel_size_nm``. Must
        be a positive, finite number; NumPy numbers are accepted. Stored as a
        Python ``float``.
    channel : str
        Channel name, for example ``"height_trace"``.
    file_path : str or pathlib.Path
        File or folder the data came from. Stored as a :class:`pathlib.Path`;
        used for default output names.
    frame_metadata : list of dict, optional
        One dict per frame, with keys from ``FRAME_METADATA_KEYS`` in
        :mod:`playnano.utils.io_utils`; other keys give a warning. A shorter
        list is padded with empty dicts. Timestamps are converted with
        :func:`playnano.utils.time_utils.normalise_timestamps`, and a frame
        without one gets ``"timestamp": None``. NumPy numbers in the dicts are
        stored as Python numbers, so the metadata can be saved as JSON.
        Default is None (no metadata).

    Attributes
    ----------
    data : numpy.ndarray
        The current frames, shape (n_frames, height, width). Processing
        replaces this array.
    pixel_size_nm : float
        Pixel size in nm for frames without their own.
    channel : str
        Channel name.
    file_path : pathlib.Path
        File or folder the data came from.
    frame_metadata : list of dict
        One dict per frame. Every dict has ``"timestamp"`` (s, or None); files
        loaded by playNano also have the other ``FRAME_METADATA_KEYS``.
    processed : dict
        Copies of the data, as arrays: ``"raw"`` before the first step, then
        one per step, keyed ``"step_<n>_<name>"`` by the processing pipeline.
    masks : dict
        Boolean mask arrays from the processing pipeline, keyed
        ``"step_<n>_<name>"``.
    analysis : dict
        Analysis results, keyed ``"step_<n>_<module name>"``.
    provenance : dict
        What was done and with what: ``"environment"`` (software versions),
        ``"acquisition"`` (see :attr:`acquisition`), ``"processing"`` (steps and
        their keys) and ``"analysis"`` (steps, results by name, frame times).
    state_backups : dict
        Data kept so changes can be undone: ``"frame_metadata_before_edit"``
        holds the frame metadata from before frames were removed.

    Raises
    ------
    TypeError
        If ``data`` is not a NumPy array.
    ValueError
        If ``data`` is not 3D, ``pixel_size_nm`` is not a positive int or
        float, or ``frame_metadata`` has more entries than there are frames.

    Examples
    --------
    >>> import numpy as np
    >>> from playnano.afm_stack import AFMImageStack
    >>> data = np.zeros((3, 64, 64))
    >>> stack = AFMImageStack(
    ...     data,
    ...     pixel_size_nm=2.0,
    ...     channel="height_trace",
    ...     file_path="demo.h5-jpk",
    ...     frame_metadata=[{"timestamp": 0.0}, {"timestamp": 0.5}],
    ... )
    >>> stack.n_frames, stack.image_shape
    (3, (64, 64))
    >>> stack.get_frame_times()
    [0.0, 0.5, 2.0]
    """

    def __init__(
        self,
        data: np.ndarray,
        pixel_size_nm: float,
        channel: str,
        file_path: str | Path,
        frame_metadata: list[dict[str, Any]] = None,
    ) -> None:
        """Create the stack. The parameters are described in the class docstring."""
        # Validate that data is a 3D NumPy array
        if not isinstance(data, np.ndarray):
            raise TypeError(f"`data` must be a NumPy array; got {type(data).__name__}")
        if data.ndim != 3:
            raise ValueError(
                f"`data` must be a 3D array (n_frames, height, width); got shape {data.shape}"  # noqa
            )
        # Validate pixel_size_nm: any real number (NumPy too), but not bool
        is_number = isinstance(
            pixel_size_nm, (int, float, np.integer, np.floating)
        ) and not isinstance(pixel_size_nm, (bool, np.bool_))
        if not is_number or not np.isfinite(pixel_size_nm) or pixel_size_nm <= 0:
            raise ValueError(
                f"`pixel_size_nm` must be a positive number; got {pixel_size_nm!r}"
            )

        self.data = data
        self.pixel_size_nm = float(pixel_size_nm)
        self.channel = channel
        self.file_path = Path(file_path)

        # Validate and pad/trim metadata to match number of frames
        n = self.data.shape[0]
        if frame_metadata is None:
            frame_metadata = [{} for _ in range(n)]

        if len(frame_metadata) < n:
            frame_metadata = frame_metadata + [{}] * (n - len(frame_metadata))
        elif len(frame_metadata) > n:
            raise ValueError(
                f"Metadata length ({len(frame_metadata)}) does not match number of frames ({n})."  # noqa: E501
            )

        # Normalise timestamps first: each frame's "timestamp" becomes seconds
        # (float) or None.
        normalised = normalise_timestamps(frame_metadata)

        # Then store any NumPy numbers as Python numbers, so the metadata can be
        # saved as JSON.
        self.frame_metadata = []
        for md in normalised:  # one dict per frame
            clean = {}
            for key, value in md.items():
                if isinstance(value, np.generic):  # any NumPy number, e.g. np.float32
                    value = value.item()  # -> plain Python float, int or bool
                clean[key] = value
            self.frame_metadata.append(clean)

        # Check only known keys are present in frame_metadata
        _known = set(FRAME_METADATA_KEYS)
        for i, md in enumerate(self.frame_metadata):
            unknown = set(md) - _known
            if unknown:
                logger.warning("frame_metadata[%d] has unknown keys: %s", i, unknown)

        # Stores processed data arrays from filters, keyed by step
        # name (e.g. 'gaussian_filter', 'remove_plane')
        self.processed: dict[str, np.ndarray] = {}
        # Stores generated masks, keyed by mask generator name (e.g. 'otsu',
        # 'threshold')
        self.masks: dict[str, np.ndarray] = {}
        # Stores analysis results by name
        self.analysis: dict[str, np.ndarray] = {}
        # Stores provenance information for the processing and analysis
        # environments and pipelines.
        self.provenance: dict[str, Any] = {
            "acquisition": {},
            "environment": {},  # to be filled when pipelines run
            "processing": {"steps": [], "keys_by_name": {}},
            "analysis": {"frame_times": None, "steps": [], "results_by_name": {}},
        }
        self.state_backups: dict[str, Any] = {}
        self._warn_if_pixel_size_changes()

    def _find_pixel_size_runs(self) -> list[dict[str, Any]]:
        """
        Group consecutive frames with the same pixel size.

        Frames are grouped on both the X size (:meth:`scaling_for_frame`) and the
        Y size (``frame_pixel_size_y_nm``, or the X size if unknown), with a
        relative tolerance of 1e-6.

        Returns
        -------
        list of dict
            ``{"frames": [first, last], "pixel_size_nm": x}`` for each group,
            with ``"pixel_size_y_nm": y`` added when Y differs from X.
        """
        runs: list[dict[str, Any]] = []
        for frame_index in range(self.data.shape[0]):
            pixel_size_x = self.scaling_for_frame(frame_index)
            if pixel_size_x is None:
                pixel_size_x = self.pixel_size_nm
            pixel_size_y = self.frame_metadata[frame_index].get("frame_pixel_size_y_nm")
            if pixel_size_y is None:
                pixel_size_y = pixel_size_x
            if runs:
                previous = runs[-1]
                previous_y = previous.get("pixel_size_y_nm", previous["pixel_size_nm"])
                if np.isclose(
                    pixel_size_x, previous["pixel_size_nm"], rtol=1e-6, atol=0.0
                ) and np.isclose(pixel_size_y, previous_y, rtol=1e-6, atol=0.0):
                    previous["frames"][1] = frame_index
                    continue
            run: dict[str, Any] = {
                "frames": [frame_index, frame_index],
                "pixel_size_nm": pixel_size_x,
            }
            if not np.isclose(pixel_size_y, pixel_size_x, rtol=1e-6, atol=0.0):
                run["pixel_size_y_nm"] = pixel_size_y
            runs.append(run)
        return runs

    def _warn_if_pixel_size_changes(self) -> None:
        """
        Warn if the pixel size changes between frames.

        Processing and analysis work in pixels, so frames recorded at different
        pixel sizes (for example a recording zoomed in partway through) cannot be
        aligned or tracked together. Uses :meth:`_find_pixel_size_runs` and, if
        there is more than one group, logs one warning naming them. Nothing is
        stored: each frame's pixel size is already in its frame metadata.
        """
        runs = self._find_pixel_size_runs()
        if len(runs) < 2:
            return

        def describe(run: dict[str, Any]) -> str:
            first, last = run["frames"]
            frames = (
                f"frame {first}" if first == last else f"frames {first}\u2013{last}"
            )
            size = f"{run['pixel_size_nm']:.4g} nm"
            if "pixel_size_y_nm" in run:
                size = (
                    f"{run['pixel_size_nm']:.4g} \u00d7 "
                    f"{run['pixel_size_y_nm']:.4g} nm"
                )
            return f"{frames}: {size}"

        # Suggest keeping the longest run of one pixel size (the first, if tied),
        # as a processing step that can be pasted into --processing as it is.
        longest_run = max(runs, key=lambda run: run["frames"][1] - run["frames"][0])
        keep_first, keep_last = longest_run["frames"]
        longest_run_frames = (
            f"frame {keep_first}"
            if keep_first == keep_last
            else f"frames {keep_first}\u2013{keep_last}"
        )
        logger.warning(
            "%s: the pixel size changes during the recording (%s). The stack's "
            "pixel_size_nm is the first frame's; each frame's own size is in its "
            "frame metadata. Before aligning frames or tracking particles, keep "
            "only frames with one pixel size. To keep the longest run (%s), add "
            'this processing step: "select_frame_range:start=%d,end=%d", which '
            "is recorded in the provenance. In Python, stack[%d:%d] also works but "
            "gives a new stack with no provenance.",
            self.file_path.name,
            ", ".join(describe(run) for run in runs),
            longest_run_frames,
            keep_first,
            keep_last + 1,
            keep_first,
            keep_last + 1,
        )

    def _resolve_step(self, step: str) -> tuple[str, callable]:
        """
        Determine the type of a step and return its callable (or None for 'clear').

        Resolution order:
          1. "clear"
          2. Mask from MASK_MAP
          3. Plugin from entry points "playnano.filters"
          4. Plugin from entry points "playnano.video_processing"
          5. Filter from FILTER_MAP
          6. Video filter from VIDEO_FILTER_MAP
          7. Stack edit function from STACK_EDIT_MAP (only ``drop_frames``
             actually edits the stack, the other functions return lists of
             indices to be passed to ``drop_frames`` - this is done within the
             ProcessingPipeline)

        Methods and attributes of the stack are not steps. Functions that are
        not built in or installed as plugins are added to a pipeline with
        ``ProcessingPipeline.add_filter(name, fn=...)`` or
        ``ProcessingPipeline.add_video_processing(name, fn=...)``; the pipeline
        keeps those itself.

        Parameters
        ----------
        step : str
            Name of the processing step (e.g., 'remove_plane', 'mask_threshold',
            'clear').

        Returns
        -------
        tuple[str, callable | None]
            - step type: one of "clear", "mask", "plugin", "filter",
              "video_filter", "video_plugin", "stack_edit"
            - callable implementing the step, or None if step_type == "clear".

        Raises
        ------
        ValueError
            If the step name is not a built-in step or an installed plugin.
        """
        # 1) Clear existing mask?
        if step == "clear":
            return "clear", None

        # 2) Mask generator?
        if step in MASK_MAP:
            return "mask", MASK_MAP[step]

        # 3) Plugin filter entry point?
        try:
            ep = next(
                ep
                for ep in metadata.entry_points(group="playnano.filters")
                if ep.name == step
            )
        except StopIteration:
            ep = None
        if ep is not None:
            fn = ep.load()
            return "plugin", fn

        # 4) Plugin 3D filter 'video processing' entry point?
        try:
            ep = next(
                ep
                for ep in metadata.entry_points(group="playnano.video_processing")
                if ep.name == step
            )
        except StopIteration:
            ep = None
        if ep is not None:
            fn = ep.load()
            return "video_plugin", fn

        # 5) Unmasked filter in FILTER_MAP?
        if step in FILTER_MAP:
            return "filter", FILTER_MAP[step]

        # 6) Video processing step in VIDEO_FILTER_MAP?
        if step in VIDEO_FILTER_MAP:
            return "video_filter", VIDEO_FILTER_MAP[step]

        # 7) Stack edit step ie. drop_frames?
        if step in STACK_EDIT_MAP:
            return "stack_edit", STACK_EDIT_MAP[step]

        # 8) No match: list the step names.
        def names(items):
            return ", ".join(items) or "none"

        groups = {
            "filters": FILTER_MAP,
            "masks": MASK_MAP,
            "video filters": VIDEO_FILTER_MAP,
            "stack edits": STACK_EDIT_MAP,
            "plugin filters": [
                ep.name for ep in metadata.entry_points(group="playnano.filters")
            ],
            "plugin video filters": [
                ep.name
                for ep in metadata.entry_points(group="playnano.video_processing")
            ],
        }
        raise ValueError(
            f"Unrecognized step '{step}'. Available steps: "
            + "; ".join(f"{label}: {names(items)}" for label, items in groups.items())
            + "; and clear (removes the current mask)."
        )

    def _execute_mask_step(
        self, mask_fn: callable, arr: np.ndarray, **kwargs
    ) -> np.ndarray:
        """
        Compute a boolean mask array by applying mask_fn to each frame.

        Parameters
        ----------
        mask_fn : callable
            Function taking a 2D NumPy array (the frame) and keyword arguments, and
            returning a boolean NumPy array of the same shape (True marks
            foreground).
        arr : np.ndarray
            3D array of shape (n_frames, H, W) to mask.
        **kwargs
            Additional parameters forwarded to mask_fn.

        Returns
        -------
        np.ndarray
            Boolean array of shape (n_frames, H, W).

        Raises
        ------
        playnano.errors.ProcessingError
            If ``mask_fn`` raises on a frame, or does not return a boolean array of
            the frame's shape (see :func:`_checked_frame_output`). The message names
            the frame; the original error is the exception's ``__cause__``.
        """
        name = getattr(mask_fn, "__name__", repr(mask_fn))
        n_frames, H, W = arr.shape
        new_mask = np.zeros((n_frames, H, W), dtype=bool)
        for i in range(n_frames):
            try:
                out = mask_fn(arr[i], **kwargs)
            except Exception as e:
                raise ProcessingError(f"Mask '{name}' failed on frame {i}: {e}") from e
            new_mask[i] = _checked_frame_output(
                out, (H, W), f"Mask '{name}'", i, mask=True
            )
        return new_mask

    def _execute_filter_step(
        self,
        filter_fn: callable,
        arr: np.ndarray,
        mask: np.ndarray | None,
        step_name: str,
        **kwargs,
    ) -> np.ndarray:
        """
        Apply a filter function to each frame, optionally using a mask.

        If mask is not None and step_name is in MASK_FILTERS_MAP, applies the masked
        version (takes frame and mask). Otherwise applies filter_fn(frame).

        Parameters
        ----------
        filter_fn : callable
            Function taking a 2D NumPy array (the frame) and keyword arguments, and
            returning a NumPy array of numbers with the same shape. Output that
            :func:`numpy.asarray` converts to such an array is accepted. A filter
            cannot change the frame size; cropping and resizing are video
            processing steps.
        arr : np.ndarray
            3D array of shape (n_frames, H, W) to filter.
        mask : np.ndarray or None
            Boolean mask array of same shape, or None.
        step_name : str
            Name of this step, used to look up masked version in MASK_FILTERS_MAP.
        **kwargs
            Additional parameters forwarded to filter function.

        Returns
        -------
        np.ndarray
            New 3D array of same shape as arr.

        Raises
        ------
        playnano.errors.ProcessingError
            If the filter raises on a frame, or does not return an array of numbers
            with the frame's shape (for example ``None``; see
            :func:`_checked_frame_output`). The message names the frame; the
            original error is the exception's ``__cause__``.
        """
        n_frames, H, W = arr.shape
        # Filters return float; an integer or bool output array would truncate
        # their results.
        out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
        new_arr = np.zeros(arr.shape, dtype=out_dtype)

        masked_fn = masked_variant(step_name, mask)
        if masked_fn is not None:
            logger.debug(f"Mask present and masked {step_name} filter selected.")
            label = f"Masked filter '{step_name}'"

            def filter_frame(i):
                return masked_fn(arr[i], mask[i], **kwargs)

        elif takes_frame_metadata(filter_fn):
            logger.debug(f"{step_name} filter applied with each frame's metadata.")
            label = f"Filter '{step_name}'"
            if len(self.frame_metadata) != n_frames:
                raise ProcessingError(
                    f"{label} needs each frame's metadata, but the stack has "
                    f"{len(self.frame_metadata)} metadata entries for "
                    f"{n_frames} frames."
                )

            def filter_frame(i):
                # A copy, so a filter cannot change the stack's metadata.
                return filter_fn(
                    arr[i], frame_metadata=dict(self.frame_metadata[i]), **kwargs
                )

        else:
            logger.debug(f"{step_name} filter applied without mask.")
            label = f"Filter '{step_name}'"

            def filter_frame(i):
                return filter_fn(arr[i], **kwargs)

        for i in range(n_frames):
            try:
                out = filter_frame(i)
            except Exception as e:
                raise ProcessingError(f"{label} failed on frame {i}: {e}") from e
            new_arr[i] = _checked_frame_output(out, (H, W), label, i)
        return new_arr

    def _execute_video_processing_step(
        self, video_fn: callable, arr: np.ndarray, **kwargs
    ) -> np.ndarray:
        """
        Execute a video processing function on a full image stack.

        This method applies a given callable to a 3D array representing an image
        stack of shape ``(n_frames, height, width)``. If the callable raises an
        error, it is raised again as :class:`~playnano.errors.ProcessingError`
        naming the step, so the pipeline stops rather than recording a step that
        did not run.

        Parameters
        ----------
        video_fn : callable
            A function that accepts a 3D NumPy array ``(n_frames, height, width)``
            and keyword arguments, and returns a 3D NumPy array with the same number
            of frames, or a tuple of that array and a metadata dict:

            ``video_fn(arr: np.ndarray, **kwargs) -> np.ndarray``

            The height and width may change (for example when cropping); the
            number of frames may not (removing frames is a stack edit). The output
            is checked by the processing pipeline.
        arr : np.ndarray
            Input 3D image stack with shape ``(n_frames, height, width)``.
        **kwargs : dict, optional
            Additional keyword arguments passed to ``video_fn``.

        Returns
        -------
        np.ndarray or tuple
            Whatever ``video_fn`` returns.

        Raises
        ------
        playnano.errors.ProcessingError
            If ``video_fn`` raises; the original error is the exception's
            ``__cause__``.

        Notes
        -----
        - This method is used by the processing pipeline to apply operations that
          need the whole stack, such as frame alignment, cropping and temporal
          filters.
        - ``video_fn`` is called once, with the keyword arguments given. The
          pipeline has already checked them against its signature when the step
          was added.
        - The output is not checked here: the pipeline checks it (see
          ``playnano.processing.pipeline._checked_video_output``).
        """
        name = getattr(video_fn, "__name__", repr(video_fn))
        try:
            return video_fn(arr, **kwargs)
        except Exception as e:
            raise ProcessingError(f"Video processing step '{name}' failed: {e}") from e

    def _execute_stack_edit_step(self, fn, arr: np.ndarray, **kwargs) -> np.ndarray:
        """
        Execute a structural edit operation on the AFMImageStack.

        This method should not be used directly outside of ProcessingPipeline.
        This internal method applies a function that modifies the structure of the stack
        (for example, dropping or reordering frames) and ensures that the associated
        frame metadata remains synchronized with the resulting array.

        The previous frame metadata is automatically backed up in
        ``self.state_backups["frame_metadata_before_edit"]`` before any modification,
        allowing later restoration through :meth:`restore_frame_metadata`.

        Parameters
        ----------
        fn : callable
            A function that performs the edit operation. Must accept the current 3D
            image stack (``arr``) as its first argument and return a modified
            3D NumPy array with shape ``(n', h, w)``.
        arr : numpy.ndarray
            The 3D input array representing the current stack data, with shape
            ``(n, height, width)``.
        **kwargs : dict
            Additional keyword arguments to pass to the edit function.
            Typically includes:

            - ``indices`` : list of int, optional
              The frame indices that were removed. If provided, the corresponding
              entries in ``self.frame_metadata`` are also dropped.

        Returns
        -------
        numpy.ndarray
            The modified 3D array after the edit has been applied.

        Raises
        ------
        RuntimeError
            If the length of ``self.frame_metadata`` does not match the number
            of frames in the returned array after editing.
        Exception
            Propagates any exception raised by the edit function ``fn``.

        Notes
        -----
        - The previous metadata state is only backed up once per edit sequence
          to prevent redundant copies.
        - This method does **not** record provenance directly; provenance
          tracking is handled by the :class:`ProcessingPipeline`.
        - Structural edits should only modify the number or ordering of frames,
          not the spatial dimensions or data type.

        See Also
        --------
        drop_frames : Remove specific frames from a stack.
        restore_frame_metadata : Restore original frame metadata after edits.
        ProcessingPipeline._execute_filter_step : Execute a standard filter step.
        """
        # Run the edit function to get the new 3D array
        new_arr = fn(arr, **kwargs)

        # Only backup once per edit series to avoid redundant copies. The stack's
        # pixel size is backed up with the metadata: both describe the raw frames.
        if "frame_metadata_before_edit" not in self.state_backups:
            self.state_backups["frame_metadata_before_edit"] = list(self.frame_metadata)
            self.state_backups["pixel_size_nm_before_edit"] = self.pixel_size_nm

        # Update frame metadata by removing corresponding entries. The indices
        # may be a list or a NumPy array, so test the length, not truthiness.
        dropped = {int(i) for i in np.ravel(kwargs.get("indices_to_drop", []))}
        if len(dropped) > 0:
            self.frame_metadata = [
                meta for i, meta in enumerate(self.frame_metadata) if i not in dropped
            ]

        # Sanity check
        if len(self.frame_metadata) != new_arr.shape[0]:
            raise RuntimeError(
                f"frame_metadata length mismatch after edit "
                f"({len(self.frame_metadata)} vs {new_arr.shape[0]})."
            )
        # pixel_size_nm is the first frame's; after dropping frames that is a
        # different frame, which may have another pixel size.
        self.pixel_size_nm = _first_frame_pixel_size(
            self.frame_metadata, self.pixel_size_nm
        )
        return new_arr

    def restore_frame_metadata(self):
        """
        Put back the frame metadata saved before frames were removed.

        Takes it out of ``state_backups["frame_metadata_before_edit"]``. Does
        nothing if there is none. :attr:`data` is not changed; see
        :meth:`restore_raw`.
        """
        backup = self.state_backups.pop("frame_metadata_before_edit", None)
        pixel_size_backup = self.state_backups.pop("pixel_size_nm_before_edit", None)
        if pixel_size_backup is not None:
            self.pixel_size_nm = pixel_size_backup
        if backup is not None:
            self.frame_metadata = backup
            logger.info("Frame metadata restored from state_backups.")
        else:
            logger.debug("No frame metadata backup found.")

    @classmethod
    def load_data(
        cls,
        path: str | Path,
        channel: str = "height_trace",
        square_pixels: bool = False,
    ) -> AFMImageStack:
        """
        Load a stack from an AFM file, a folder of frames, or a saved playNano file.

        Calls :func:`playnano.io.loader.load_afm_stack`, which picks the reader
        from the file extension.

        Parameters
        ----------
        path : str or pathlib.Path
            File or folder to load.
        channel : str, optional
            Channel to read. Ignored for files saved by playNano, which keep their
            own channel. Default is ``"height_trace"``.
        square_pixels : bool, optional
            If True and the pixels are not square, resample the frames so they
            are (linear interpolation, recorded in :attr:`acquisition`). If
            False, a warning names the X and Y pixel sizes. See
            :func:`playnano.io.loader.load_afm_stack`. Default is False.

        Returns
        -------
        AFMImageStack
            The stack. Files saved by playNano also restore ``processed``,
            ``masks`` and ``provenance``.

        Raises
        ------
        FileNotFoundError
            If the path does not exist, or a folder holds no known file type.
        ValueError
            If the file type is not supported, or ``square_pixels`` is True and
            the frames cannot be resampled.
        """
        from playnano.io.loader import load_afm_stack

        afm = load_afm_stack(path, channel, square_pixels=square_pixels)
        afm.frame_metadata = normalise_timestamps(afm.frame_metadata)
        afm.provenance.setdefault("processing", {"steps": [], "keys_by_name": {}})

        return afm

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return self.data.shape[0]

    @property
    def height(self) -> int:
        """Height of each frame, in pixels (rows)."""
        return self.data.shape[1]

    @property
    def width(self) -> int:
        """Width of each frame, in pixels (columns)."""
        return self.data.shape[2]

    @property
    def image_shape(self) -> tuple[int, int]:
        """Shape of each frame, ``(height, width)``, in pixels."""
        return self.data.shape[1:]

    def get_frame(self, index: int) -> np.ndarray:
        """
        Return one frame.

        Parameters
        ----------
        index : int
            Frame index; negative values count from the end.

        Returns
        -------
        numpy.ndarray
            The frame, shape (height, width). It is a view of :attr:`data`, so
            changing it changes the stack.

        Raises
        ------
        IndexError
            If ``index`` is out of range.
        """
        return self.data[index]

    def get_frame_metadata(self, index: int) -> dict[str, Any]:
        """
        Return one frame's metadata.

        Parameters
        ----------
        index : int
            Frame index, from 0 to ``n_frames - 1``. Negative values are not
            accepted.

        Returns
        -------
        dict
            The frame's metadata dict itself, not a copy.

        Raises
        ------
        IndexError
            If ``index`` is out of range.
        """
        if 0 <= index < len(self.frame_metadata):
            return self.frame_metadata[index]
        else:
            raise IndexError(f"Frame metadata index {index} out of range")

    def get_frames(self) -> list[np.ndarray]:
        """
        Return all frames as a list.

        Returns
        -------
        list of numpy.ndarray
            One 2D array per frame; each is a view of :attr:`data`.
        """
        return [self.get_frame(i) for i in range(self.n_frames)]

    def frames_with_metadata(self):
        """
        Iterate over the frames with their index and metadata.

        Yields
        ------
        tuple of (int, numpy.ndarray, dict)
            Frame index, frame (a view of :attr:`data`) and metadata dict.
        """
        for idx, (image, meta) in enumerate(
            zip(self.data, self.frame_metadata, strict=False)
        ):
            if image is not None:
                yield idx, image, meta
            else:
                logger.warning(f"Warning: Frame {idx} is None and skipped")

    def __getitem__(self, idx: int | slice) -> np.ndarray | AFMImageStack:
        """
        Return a frame (``stack[i]``) or a new stack of some frames (``stack[a:b]``).

        Parameters
        ----------
        idx : int or slice
            An integer (Python or NumPy) gives that frame. A
            slice gives a new stack with those frames and their metadata, the same
            channel and file path, and no processed data, masks, results or
            provenance. Its ``pixel_size_nm`` is its first frame's (this stack's,
            if that frame does not record one). Its data is a view of this
            stack's data.

        Returns
        -------
        numpy.ndarray or AFMImageStack
            The frame, or the new stack.

        Raises
        ------
        TypeError
            If ``idx`` is neither an integer nor a slice.
        IndexError
            If an integer index is out of range.
        """
        if isinstance(idx, (int, np.integer)):
            return self.data[int(idx)]
        if isinstance(idx, slice):
            sub_data = self.data[idx]
            sub_meta = self.frame_metadata[idx]
            return AFMImageStack(
                data=sub_data,
                pixel_size_nm=_first_frame_pixel_size(sub_meta, self.pixel_size_nm),
                channel=self.channel,
                file_path=self.file_path,
                frame_metadata=sub_meta,
            )
        raise TypeError(f"Invalid index type: {type(idx).__name__}")

    def export_processing_log(self, path: str) -> None:
        """
        Save the environment and processing provenance as a JSON file.

        The file holds ``{"environment": ..., "processing": {"steps": ...,
        "keys_by_name": ...}}`` from :attr:`provenance`.

        Parameters
        ----------
        path : str or pathlib.Path
            File to write. Its folder is created if missing; an existing file is
            overwritten.
        """
        from playnano.analysis.utils.common import NumpyEncoder

        record = {
            "environment": self.provenance.get("environment", {}),
            "processing": self.provenance.get("processing", {}),
        }

        dir = os.path.dirname(path)
        if dir:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(record, f, indent=2, cls=NumpyEncoder)

    def time_for_frame(self, idx: int) -> float:
        """
        Return a frame's time in seconds, or its index if it has no time.

        Parameters
        ----------
        idx : int
            Frame index.

        Returns
        -------
        float
            The frame's ``"timestamp"``, or ``float(idx)`` if it is missing or
            None.

        Raises
        ------
        IndexError
            If ``idx`` is out of range.

        Examples
        --------
        >>> import numpy as np
        >>> from playnano.afm_stack import AFMImageStack
        >>> stack = AFMImageStack(
        ...     np.zeros((3, 4, 4)),
        ...     1.0,
        ...     "height_trace",
        ...     "demo.h5-jpk",
        ...     frame_metadata=[{"timestamp": 0.0}, {}, {"timestamp": 0.4}],
        ... )
        >>> stack.time_for_frame(1), stack.time_for_frame(2)
        (1.0, 0.4)
        """
        ts = self.frame_metadata[idx].get("timestamp", None)
        return float(idx) if ts is None else ts

    def scaling_for_frame(self, idx: int) -> float:
        """
        Return a frame's pixel size in nm.

        Parameters
        ----------
        idx : int
            Frame index.

        Returns
        -------
        float
            The frame's ``"frame_pixel_size_nm"``, or :attr:`pixel_size_nm` if the
            frame has no such key. A key set to None returns None.

        Raises
        ------
        IndexError
            If ``idx`` is out of range.

        Examples
        --------
        >>> import numpy as np
        >>> from playnano.afm_stack import AFMImageStack
        >>> stack = AFMImageStack(
        ...     np.zeros((2, 4, 4)),
        ...     1.0,
        ...     "height_trace",
        ...     "demo.h5-jpk",
        ...     frame_metadata=[{"frame_pixel_size_nm": 2.0}, {}],
        ... )
        >>> stack.scaling_for_frame(0), stack.scaling_for_frame(1)
        (2.0, 1.0)
        """
        return self.frame_metadata[idx].get("frame_pixel_size_nm", self.pixel_size_nm)

    def get_frame_times(self) -> list[float]:
        """
        Return every frame's time in seconds.

        Uses :meth:`time_for_frame`, so a frame without a time gets its index.

        Returns
        -------
        list of float
            One time per frame.

        Examples
        --------
        >>> import numpy as np
        >>> from playnano.afm_stack import AFMImageStack
        >>> stack = AFMImageStack(
        ...     np.zeros((3, 4, 4)),
        ...     1.0,
        ...     "height_trace",
        ...     "demo.h5-jpk",
        ...     frame_metadata=[{"timestamp": 0.0}, {"timestamp": 0.5}],
        ... )
        >>> stack.get_frame_times()
        [0.0, 0.5, 2.0]
        """
        return [self.time_for_frame(i) for i in range(len(self.frame_metadata))]

    def channel_for_frame(self, idx: int) -> str:
        """
        Return a frame's channel name.

        Parameters
        ----------
        idx : int
            Frame index.

        Returns
        -------
        str
            The frame's ``"channel"`` metadata if it has one, otherwise
            :attr:`channel`.

        Raises
        ------
        IndexError
            If ``idx`` is out of range.
        """
        return self.frame_metadata[idx].get("channel", self.channel)

    @property
    def acquisition(self) -> dict[str, Any]:
        """
        Settings of the whole recording, from the file's header.

        For example whether the scan was bidirectional, or the file version,
        depending on the format; empty if the reader found none. Stored in
        ``provenance["acquisition"]``, and kept when frames are removed.
        """
        return self.provenance.setdefault("acquisition", {})

    def restore_raw(self) -> np.ndarray:
        """
        Restore the original data by loading from the 'raw' snapshot in self.processed.

        Copies ``processed["raw"]`` into :attr:`data` and calls
        :meth:`restore_frame_metadata`. :attr:`processed`, :attr:`masks` and
        :attr:`provenance` are not changed.

        Returns
        -------
        numpy.ndarray
            The restored data.

        Raises
        ------
        KeyError
            If there is no ``processed["raw"]``.
        """
        if "raw" not in self.processed:
            raise KeyError("No raw data snapshot available to restore.")

        self.data = self.processed["raw"].copy()
        logger.info("Data restored from raw snapshot.")
        # Restore frame metadata if it was backed up
        self.restore_frame_metadata()
        logger.debug(
            "Metadata restored from state_backups['frame_metadata_before_edit']."
        )
        return self.data
