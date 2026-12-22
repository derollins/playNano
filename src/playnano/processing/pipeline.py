"""
The ProcessingPipeline class, which runs processing steps on an AFMImageStack.

A pipeline runs masks, 2D filters, video processing and stack edits in order.
It stores each step's output in ``stack.processed`` (or ``stack.masks`` for
masks) and records what was done in ``stack.provenance["processing"]``, and the
software environment in ``stack.provenance["environment"]``.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import logging
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import numpy as np

from playnano.afm_stack import AFMImageStack, masked_variant
from playnano.errors import ProcessingError, StepParameterError
from playnano.processing import registry
from playnano.processing.registry import StepSource
from playnano.utils.system_info import gather_environment_info
from playnano.utils.time_utils import utc_now_iso

logger = logging.getLogger(__name__)

# Video processing steps that move frame content even when the frame size stays
# the same, so a mask made before them no longer matches the data.
_MOVES_CONTENT = frozenset({"align_frames", "rolling_frame_align"})


def _function_name(fn: Any) -> str:
    """
    Return ``module.qualname`` for a function, for provenance.

    Parameters
    ----------
    fn : callable
        The function.

    Returns
    -------
    str
        For example ``"my_analysis.steps.level_masked"``. Objects without a
        ``__qualname__`` (such as :func:`functools.partial` objects) use their
        type's name.
    """
    module = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None) or type(fn).__name__
    return f"{module}.{qualname}" if module else qualname


def _code_sha256(fn: Any) -> str | None:
    """
    Return the SHA-256 hash of a function's source code, or None.

    Parameters
    ----------
    fn : callable
        The function.

    Returns
    -------
    str or None
        Hex digest of :func:`inspect.getsource` encoded as UTF-8, or None if the
        source cannot be read (for example a function defined with ``exec``, a
        built-in or C function, or a :func:`functools.partial` object).

    Notes
    -----
    The hash shows whether the code someone has now is the code that ran. It
    covers the function's own source only, not functions it calls. For a lambda
    it covers the whole source line, and in a notebook it depends on the cell.
    """
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        return None
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _check_step_parameters(
    name: str, step_type: str, fn: Any, kwargs: dict[str, Any]
) -> None:
    """
    Check that a step accepts the given parameters.

    The step's function is called with the frame (or stack) first and the
    parameters as keyword arguments, so the parameters are checked against its
    signature with a placeholder for the first argument.

    Parameters
    ----------
    name : str
        Step name, for the error message.
    step_type : str
        The step's kind, from :func:`playnano.processing.registry.resolve_step`.
    fn : callable or None
        The step's function (None for ``"clear"``).
    kwargs : dict
        The parameters to check.

    Raises
    ------
    playnano.errors.StepParameterError
        If the function does not accept a parameter, or a required parameter is
        missing. The message lists the parameters the step accepts. A subclass of
        :class:`TypeError`.

    Notes
    -----
    Functions whose signature cannot be read (some built-in or C functions) are
    not checked. A function that takes ``**kwargs`` accepts any name. Masked
    filters are checked through their unmasked version, which accepts the same
    parameters (checked by a test).
    """
    if step_type == "clear":
        if kwargs:
            raise StepParameterError(
                f"Step 'clear' takes no parameters; got {sorted(kwargs)}."
            )
        return
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return
    if "frame_metadata" in kwargs and "frame_metadata" in sig.parameters:
        raise StepParameterError(
            f"Step '{name}': frame_metadata is passed by the pipeline (each "
            "frame's metadata) and cannot be set as a parameter."
        )
    try:
        sig.bind(None, **kwargs)
    except TypeError as e:
        accepted = [
            p.name
            for p in list(sig.parameters.values())[1:]
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            and p.name != "frame_metadata"
        ]
        raise StepParameterError(
            f"Step '{name}': {e}. Its parameters are: "
            f"{', '.join(accepted) if accepted else 'none'}."
        ) from None


def _checked_video_output(out: Any, n_frames: int, step_name: str) -> np.ndarray:
    """
    Check a video processing step's output and return it as an array.

    Video processing steps must return a 3D NumPy array ``(n_frames, height,
    width)`` of numbers with the same number of frames as they were given. The
    height and width may change (for example when cropping). Output that
    :func:`numpy.asarray` converts to such an array is accepted and converted.

    Parameters
    ----------
    out : object
        The step's output (the array part, if it returned an array and metadata).
    n_frames : int
        Number of frames the step was given.
    step_name : str
        Step name, for the error message.

    Returns
    -------
    numpy.ndarray
        ``out`` as an array.

    Raises
    ------
    playnano.errors.ProcessingError
        If ``out`` is None, cannot be converted to an array, is not 3D, has a
        different number of frames, or does not hold numbers. Removing frames is a
        stack edit, which also updates the frame metadata.
    """
    label = f"Video processing step '{step_name}'"
    expected = f"expected a 3D NumPy array with {n_frames} frames"
    if out is None:
        raise ProcessingError(f"{label} returned None; {expected}.")
    try:
        arr = np.asarray(out)
    except (TypeError, ValueError) as e:
        raise ProcessingError(
            f"{label} returned {type(out).__name__}, which could not be converted "
            f"to a NumPy array ({e}); {expected}."
        ) from e
    if arr.ndim != 3:
        raise ProcessingError(
            f"{label} returned an array with {arr.ndim} dimensions; {expected}."
        )
    if arr.shape[0] != n_frames:
        raise ProcessingError(
            f"{label} returned {arr.shape[0]} frames; {expected}. Removing frames "
            "is a stack edit (for example drop_frames), which also updates the "
            "frame metadata."
        )
    if arr.dtype.kind not in "biuf":
        raise ProcessingError(
            f"{label} returned an array of {arr.dtype}; {expected} of numbers."
        )
    return arr


@dataclass(frozen=True)
class _Step:
    """
    A step in a pipeline, looked up when it was added.

    Parameters
    ----------
    name : str
        The step name.
    params : dict
        The step's parameters.
    kind : str
        The step's kind, from :func:`playnano.processing.registry.resolve_step`.
    fn : callable or None
        The step's function; None for ``"clear"``.
    source : playnano.processing.registry.StepSource
        Where the step came from.
    """

    name: str
    params: dict[str, Any]
    kind: str
    fn: Callable | None
    source: StepSource


class ProcessingPipeline:
    """
    Run a sequence of processing steps on an AFMImageStack and record provenance.

    Steps are added with :meth:`add_filter`, :meth:`add_mask` and
    :meth:`clear_mask`, and run in order by :meth:`run`. Each step is a name and
    keyword arguments; the name decides what kind of step it is:

    - ``"clear"``: removes the current mask.
    - A mask (see :mod:`~playnano.processing.mask_generators`): makes a boolean
      mask, stored in ``stack.masks``. Masks made one after another are combined
      with logical OR until the next ``clear``.
    - A 2D filter (see :mod:`~playnano.processing.filters`): applied to every
      frame. While a mask is active, the masked version from
      :mod:`~playnano.processing.masked_filters` is used if there is one.
    - A video processing step (see
      :mod:`~playnano.processing.video_processing`): applied to the whole stack.
      If it changes the frame size, or aligns frames, it also clears the current
      mask, with a warning.
    - A stack edit (see :mod:`~playnano.processing.stack_edit`): removes frames
      and the matching frame metadata. It also clears the current mask.
    - A filter or video processing plugin registered under the
      ``playnano.filters`` or ``playnano.video_processing`` entry point group.

    Functions that are not built in or installed as plugins can be added with
    ``add_filter(name, fn=...)`` or :meth:`add_video_processing`. These custom
    steps are for trying out code before packaging it as a plugin; they are
    recorded as custom in the provenance. See :meth:`add_filter`.

    Every :meth:`run` starts from the raw data, so running a pipeline twice
    gives the same result as running it once.

    Parameters
    ----------
    stack : AFMImageStack
        The stack to process. It is changed in place by :meth:`run`.

    Examples
    --------
    >>> from playnano.afm_stack import AFMImageStack
    >>> from playnano.processing.pipeline import ProcessingPipeline
    >>> stack = AFMImageStack.load_data("tests/resources/sample_0.h5-jpk")
    >>> pipeline = ProcessingPipeline(stack)
    >>> (pipeline.add_filter("remove_plane")
    ...          .add_mask("mask_threshold", threshold=1.0)
    ...          .add_filter("polynomial_flatten", order=2)
    ...          .clear_mask())  # doctest: +ELLIPSIS
    <playnano.processing.pipeline.ProcessingPipeline object at ...>
    >>> result = pipeline.run()
    >>> sorted(stack.processed)
    ['raw', 'step_1_remove_plane', 'step_3_polynomial_flatten']
    >>> sorted(stack.masks)
    ['step_2_mask_threshold']
    """

    def __init__(self, stack: AFMImageStack) -> None:
        """Store the stack to process; see the class description."""
        self.stack = stack
        # The steps in order, each looked up when it was added.
        self._steps: list[_Step] = []
        # Custom steps added with fn=: name -> (kind, function)
        self._custom_steps: dict[str, tuple[str, Callable]] = {}

    @property
    def steps(self) -> list[tuple[str, dict[str, Any]]]:
        """
        The steps added so far, as ``(name, parameters)`` pairs.

        Returns
        -------
        list of tuple
            A new list each time: add steps with :meth:`add_filter`,
            :meth:`add_mask`, :meth:`add_video_processing` and
            :meth:`clear_mask`.
        """
        return [(step.name, step.params) for step in self._steps]

    def _add_step(self, name: str, kwargs: dict[str, Any]) -> ProcessingPipeline:
        """
        Look up a step, check its parameters, and add it to the pipeline.

        Parameters
        ----------
        name : str
            Step name: a built-in step, an installed plugin, or a custom step
            already added to this pipeline with ``fn=``.
        kwargs : dict
            The step's parameters.

        Returns
        -------
        ProcessingPipeline
            This pipeline.

        Raises
        ------
        ValueError
            If the step name is not recognised.
        playnano.errors.StepParameterError
            If the step does not accept one of the parameters, or a required
            parameter is missing (a subclass of :class:`TypeError`).
        """
        kind, fn, source = registry.resolve_step(name, self._custom_steps)
        _check_step_parameters(name, kind, fn, kwargs)
        self._steps.append(_Step(name, kwargs, kind, fn, source))
        return self

    def _is_registered(self, name: str) -> bool:
        """
        Return True if ``name`` is a built-in step or an installed plugin.

        Parameters
        ----------
        name : str
            Step name.

        Returns
        -------
        bool
            Whether :func:`playnano.processing.registry.resolve_step` finds the
            name without custom steps, or more than one package adds it (see
            :func:`playnano.processing.registry.clash_message`): a custom step
            cannot take that name either.
        """
        return registry.is_step(name) or registry.clash_message(name) is not None

    def _add_custom_step(
        self, name: str, fn: Callable, kwargs: dict[str, Any], kind: str
    ) -> ProcessingPipeline:
        """
        Check a custom step and add it to the pipeline.

        Parameters
        ----------
        name : str
            Name for the step, used in ``stack.processed`` keys and provenance.
        fn : callable
            The step's function.
        kwargs : dict
            The step's parameters.
        kind : {"filter", "video_processing"}
            ``"filter"`` for a function applied to each frame,
            ``"video_processing"`` for one applied to the whole stack.

        Returns
        -------
        ProcessingPipeline
            This pipeline.

        Raises
        ------
        TypeError
            If ``fn`` is not callable.
        ValueError
            If ``name`` is empty, is ``"clear"``, a built-in step or an installed
            plugin, or was already added to this pipeline with a different
            function.
        playnano.errors.StepParameterError
            If ``fn`` has a parameter called ``fn``, does not accept one of the
            parameters, or a required parameter is missing.
        """
        adding_method = "add_filter" if kind == "filter" else "add_video_processing"
        if not callable(fn):
            raise TypeError(
                f"Custom step '{name}': fn must be a function; got "
                f"{type(fn).__name__}."
            )
        if not isinstance(name, str) or not name:
            raise ValueError("A custom step needs a name (a non-empty string).")
        if name == "clear" or self._is_registered(name):
            raise ValueError(
                f"'{name}' is already a playNano step (built in or from an "
                "installed plugin); give the custom step another name."
            )
        previously_added = self._custom_steps.get(name)
        if previously_added is not None and previously_added != (kind, fn):
            raise ValueError(
                f"Custom step '{name}' was already added to this pipeline with a "
                "different function; give this one another name."
            )
        try:
            function_parameters = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            function_parameters = {}
        if "fn" in function_parameters:
            raise StepParameterError(
                f"Custom step '{name}': its function has a parameter called 'fn', "
                f"which {adding_method} uses for the function itself. Rename the "
                "parameter."
            )
        _check_step_parameters(name, kind, fn, kwargs)
        self._custom_steps[name] = (kind, fn)
        self._steps.append(_Step(name, kwargs, kind, fn, registry.CUSTOM_SOURCE))
        return self

    def add_mask(
        self, mask_name: str, fn: Callable | None = None, **kwargs
    ) -> ProcessingPipeline:
        """
        Add a mask step.

        Parameters
        ----------
        mask_name : str
            Name of the mask, for example ``"mask_threshold"``.
        fn : None
            Not supported: masks must be built in. Given only so that passing a
            function gives a clear error.
        **kwargs
            Arguments for the mask function, for example ``threshold=1.0``.

        Returns
        -------
        ProcessingPipeline
            This pipeline, so calls can be chained.

        Raises
        ------
        TypeError
            If ``fn`` is given. A custom filter
            (``add_filter(name, fn=...)``) can make and use its own mask.
        ValueError
            If the step name is not recognised.
        playnano.errors.StepParameterError
            If the mask function does not accept one of the arguments, or a
            required argument is missing. The message lists the arguments it
            accepts. A subclass of :class:`TypeError`.

        Notes
        -----
        If a mask is already active, the new mask is combined with it by logical
        OR. The step is identified by its name, so this does the same as
        :meth:`add_filter`; the two names only make pipelines easier to read.
        """
        if fn is not None:
            raise TypeError(
                f"add_mask('{mask_name}', fn=...): custom mask functions are not "
                "supported; masks must be built in. A custom filter "
                "(add_filter(name, fn=...)) can make and use its own mask."
            )
        return self._add_step(mask_name, kwargs)

    def add_filter(
        self, filter_name: str, fn: Callable | None = None, **kwargs
    ) -> ProcessingPipeline:
        """
        Add a processing step: a 2D filter, video processing step, stack edit or plugin.

        Parameters
        ----------
        filter_name : str
            Name of the step, for example ``"remove_plane"`` or ``"align_frames"``.
        fn : callable, optional
            A custom function to run on each frame under the name
            ``filter_name``, instead of a built-in step or plugin. Not meant for
            general use; see the Notes.
        **kwargs
            Arguments for the step, for example ``order=2``.

        Returns
        -------
        ProcessingPipeline
            This pipeline, so calls can be chained.

        Raises
        ------
        ValueError
            If the step name is not recognised; or, with ``fn``, if the name is
            already a built-in step or installed plugin (they cannot be
            replaced), or was added to this pipeline with another function.
        TypeError
            If ``fn`` is not callable.
        playnano.errors.StepParameterError
            If the step does not accept one of the arguments, or a required
            argument is missing. The message lists the arguments it accepts. A
            subclass of :class:`TypeError`. Also if ``fn`` has a parameter
            called ``fn``.

        Notes
        -----
        If a mask is active when a 2D filter runs, the masked version of the filter
        is used if there is one; otherwise the filter is applied to the whole frame.
        The step is identified by its name, so this does the same as
        :meth:`add_mask`.

        **Custom steps** (``fn=``) are a way to try out a new filter before making
        it a plugin. ``fn`` is called as ``fn(frame, **kwargs)`` for each 2D frame
        and must return an array of numbers of the same shape; if it has a
        ``frame_metadata`` parameter, it is also passed the frame's metadata
        (as built-in ``no_data_to_nan`` is). It is checked like
        any step, but its results depend on code that playNano cannot install:
        provenance records it as ``"source": "custom"`` with its module, name and
        a SHA-256 hash of its source, and a warning is logged once per run. Custom
        steps cannot be used from the command line or processing files, and the
        mask is not passed to them. For results others should reproduce, package
        the function as a plugin (see "Write your own plugin" in the processing
        docs). Once added, the step can be added again by name alone.
        """
        if fn is None:
            return self._add_step(filter_name, kwargs)
        return self._add_custom_step(filter_name, fn, kwargs, "filter")

    def add_video_processing(
        self, name: str, fn: Callable, **kwargs
    ) -> ProcessingPipeline:
        """
        Add a custom video processing step: a function applied to the whole stack.

        Not meant for general use: this is a way to try out a new video
        processing step before making it a plugin. Built-in video processing
        steps and plugins are added with :meth:`add_filter`.

        Parameters
        ----------
        name : str
            Name for the step, used in ``stack.processed`` keys and provenance.
            It cannot be a built-in step or an installed plugin.
        fn : callable
            Called as ``fn(stack_array, **kwargs)`` with the ``(n_frames, height,
            width)`` array. Must return a 3D array of numbers with the same number
            of frames (the height and width may change), or a tuple ``(array,
            metadata)`` whose metadata dict is stored in the step's provenance.
        **kwargs
            Arguments for ``fn``.

        Returns
        -------
        ProcessingPipeline
            This pipeline, so calls can be chained.

        Raises
        ------
        TypeError
            If ``fn`` is not callable.
        ValueError
            If ``name`` is already a built-in step or installed plugin, or was
            added to this pipeline with another function.
        playnano.errors.StepParameterError
            If ``fn`` does not accept one of the arguments, a required argument
            is missing, or ``fn`` has a parameter called ``fn``.

        Notes
        -----
        As for custom filters (see :meth:`add_filter`), provenance records the
        step as ``"source": "custom"`` with its module, name and a SHA-256 hash of
        its source, and a warning is logged once per run. If the step changes the
        frame size, the current mask is cleared with a warning. A step that moves
        frame content without changing the size cannot be detected, so add a new
        mask after it if later filters need one.
        """
        return self._add_custom_step(name, fn, kwargs, "video_processing")

    def clear_mask(self) -> ProcessingPipeline:
        """
        Add a step that removes the current mask.

        Filters after this step are applied to whole frames until a new mask is
        added.

        Returns
        -------
        ProcessingPipeline
            This pipeline, so calls can be chained.
        """
        return self._add_step("clear", {})

    def run(self) -> np.ndarray:
        """
        Run the steps in order on the stack.

        Every run starts from the raw data, so running a pipeline twice gives the
        same result as running it once:

        - If ``stack.processed["raw"]`` exists (from an earlier run, or a saved
          NPZ or HDF5 bundle), the run starts from it, the frame metadata saved
          before any frames were removed is put back, and the previous run's
          ``step_*`` entries are removed from ``stack.processed`` and
          ``stack.masks``.
        - Otherwise the current data is saved as ``stack.processed["raw"]`` first.
          If the stack's provenance already lists processing steps but there is
          no raw data (for example a stack loaded from an OME-TIFF bundle), a
          warning is logged, processing continues from the current data, and the
          earlier step records are kept in
          ``stack.provenance["processing"]["earlier_steps"]``.

        So data set by hand with ``stack.data = ...`` after a run is not what the
        next run processes; make a new
        :class:`~playnano.afm_stack.AFMImageStack` from it instead. If
        ``stack.analysis`` holds results, a warning says they were computed from
        the earlier data. After the last step the result replaces ``stack.data``.

        A video processing step that changes the frame size, ``align_frames``,
        ``rolling_frame_align`` and every stack edit clear the active mask, with a
        warning; the step's record then has ``mask_cleared: True``. Masks already
        stored in ``stack.masks`` are kept as they were made.

        Each step's output is stored under a key ``"step_<n>_<name>"``, where ``n``
        counts from 1:

        - 2D filters and video processing steps: in ``stack.processed``.
        - Stack edits: in ``stack.processed``, always named ``"step_<n>_drop_frames"``.
        - Masks: in ``stack.masks``. A mask combined with an earlier one is named
          after both, for example ``"step_3_mask_threshold_mask_below_threshold"``.

        The provenance of each run replaces that of any earlier run:

        - ``stack.provenance["processing"]["steps"]``: one record per step, with its
          index, name, parameters, timestamp, ``step_type`` (the step's kind:
          ``"clear"``, ``"mask"``, ``"filter"``, ``"video_processing"`` or
          ``"stack_edit"``, the same for built-in steps, plugins and custom
          steps), ``version`` (the function's ``__version__``, or None),
          ``source`` and ``source_version`` (``"playnano"`` and its version for
          built-in steps, the installed package and its version for plugins,
          ``"custom"`` and None for custom steps), function module, the key of
          its output (``processed_key`` or ``mask_key``) and a summary of the
          output's shape and dtype. ``source_editable: True`` is added when a
          plugin's package is installed in editable mode, and a warning is logged once
          per run, as the recorded version may not match the code. Video
          processing steps also store their metadata. 2D filter steps store
          ``masked``: True if a mask was active and the filter's masked version
          ran, in which case ``masked_function``, ``version`` and
          ``function_module`` describe that masked version. Custom steps (added
          with ``fn=``) also store ``function`` (module and qualified name) and
          ``code_sha256`` (hash of the function's source, or None).
        - ``stack.provenance["processing"]["keys_by_name"]``: step name to the keys
          of its outputs, in order.
        - ``stack.provenance["processing"]["packages"]``: playNano and every
          package that supplied a step in the run, with its version, for example
          ``{"playnano": "0.6.0", "pnanolocz": "0.3.1"}``. Custom steps are not
          packages; they are listed in ``custom_steps``.
        - ``stack.provenance["processing"]["custom_steps"]``: one entry per custom
          step used in the run (``name``, ``kind``, ``function``, ``version``,
          ``code_sha256``); an empty list if there are none.
        - ``stack.provenance["environment"]``: Python, platform and package
          versions.

        Returns
        -------
        numpy.ndarray
            The processed stack, also stored in ``stack.data``.

        Raises
        ------
        playnano.errors.ProcessingError
            If a step fails. The run stops at that step and the stack is left as it
            was before the run: its data, frame metadata, processed copies, masks
            and provenance are restored. The message names the step (and the frame,
            for steps applied frame by frame); the original error is the
            exception's ``__cause__``.
        """
        before = self._save_stack_state()
        step_idx, step_name = 0, ""
        try:
            self._reset_to_raw()
            arr = self.stack.processed["raw"].copy()
            self._prepare_environment_and_provenance()
            self._warn_about_custom_steps()
            self._warn_about_editable_sources()
            mask = None
            for step_idx, step in enumerate(self._steps, start=1):
                step_name = step.name
                arr, mask = self._run_single_step(
                    step_idx,
                    step_name,
                    step.params,
                    arr,
                    mask,
                    resolved=(step.kind, step.fn, step.source),
                )
        except Exception:
            self._restore_stack_state(before)
            logger.error(
                "Processing stopped at step %d of %d ('%s'); the stack is unchanged.",
                step_idx,
                len(self._steps),
                step_name,
            )
            raise

        self.stack.data = arr
        self._finalise_provenance()
        logger.info("Processing pipeline completed successfully.")
        return arr

    # -------------------------------------------------------------------------
    # Core setup and teardown helpers
    # -------------------------------------------------------------------------

    def _save_stack_state(self) -> dict[str, Any]:
        """
        Save what a run can change, so a failed run can be undone.

        Returns
        -------
        dict
            Shallow copies of ``processed``, ``masks``, ``frame_metadata`` and
            ``state_backups``, the stack's ``pixel_size_nm``, and deep copies of
            the processing and environment provenance. Arrays are not copied:
            steps make new arrays rather than changing existing ones, and
            ``stack.data`` is only replaced at the end of a successful run.
        """
        prov = self.stack.provenance
        return {
            "processed": dict(self.stack.processed),
            "masks": dict(self.stack.masks),
            "frame_metadata": list(self.stack.frame_metadata),
            "pixel_size_nm": self.stack.pixel_size_nm,
            "state_backups": dict(self.stack.state_backups),
            "processing": copy.deepcopy(prov.get("processing")),
            "environment": copy.deepcopy(prov.get("environment")),
            "had_environment": "environment" in prov,
        }

    def _restore_stack_state(self, saved: dict[str, Any]) -> None:
        """
        Put back the state saved by :meth:`_save_stack_state`.

        Parameters
        ----------
        saved : dict
            The dict returned by :meth:`_save_stack_state`.
        """
        self.stack.processed = saved["processed"]
        self.stack.masks = saved["masks"]
        self.stack.frame_metadata = saved["frame_metadata"]
        self.stack.pixel_size_nm = saved["pixel_size_nm"]
        self.stack.state_backups = saved["state_backups"]
        prov = self.stack.provenance
        prov["processing"] = saved["processing"]
        if saved["had_environment"]:
            prov["environment"] = saved["environment"]
        else:
            prov.pop("environment", None)

    def _prepare_environment_and_provenance(self) -> None:
        """
        Record environment metadata and reset processing provenance.

        This method overwrites the previous environment information and clears
        the previous run's step records. ``earlier_steps`` (see :meth:`run`) is
        kept.

        Side Effects
        ------------
        - Modifies `stack.provenance["environment"]`.
        - Clears `stack.provenance["processing"]["steps"]`.
        - Clears `stack.provenance["processing"]["keys_by_name"]`.
        """
        env = gather_environment_info()
        self.stack.provenance["environment"] = env
        proc_prov = self.stack.provenance["processing"]
        proc_prov["steps"].clear()
        proc_prov["keys_by_name"].clear()

    def _reset_to_raw(self) -> None:
        """
        Reset the stack to its raw state, ready for a new run.

        Called before the provenance is reset, so it can still see the previous
        run's steps. See :meth:`run` for what is reset. Afterwards
        ``stack.processed["raw"]`` always exists and is the data to process.

        Side Effects
        ------------
        - Sets ``stack.processed["raw"]`` to a copy of the current data if missing.
        - Restores ``stack.frame_metadata`` from
          ``stack.state_backups["frame_metadata_before_edit"]``, and
          ``stack.pixel_size_nm`` from ``"pixel_size_nm_before_edit"``.
        - Removes ``step_*`` keys from ``stack.processed`` and ``stack.masks``.
        - May set ``stack.provenance["processing"]["earlier_steps"]``.
        """
        stack = self.stack
        processing_provenance = stack.provenance["processing"]
        if getattr(stack, "analysis", None):
            logger.warning(
                "stack.analysis holds results computed from the data before this "
                "processing run; run the analysis again to update them."
            )
        if "raw" not in stack.processed:
            earlier_steps = processing_provenance.get("steps")
            if earlier_steps:
                # A slice of an unprocessed stack records only the slice: no
                # processing is lost, so there is nothing to warn about.
                if any(step.get("added_by") != "slice" for step in earlier_steps):
                    logger.warning(
                        "This stack was processed before (%d steps recorded) but "
                        "has no raw data, so processing continues from the "
                        "processed data. The earlier steps are kept in "
                        "provenance['processing']['earlier_steps'].",
                        len(earlier_steps),
                    )
                # Add to steps kept by an earlier slice or run, in order.
                processing_provenance["earlier_steps"] = list(
                    processing_provenance.get("earlier_steps") or []
                ) + copy.deepcopy(earlier_steps)
            stack.processed["raw"] = stack.data.copy()
            return
        metadata_before_edit = stack.state_backups.pop(
            "frame_metadata_before_edit", None
        )
        if metadata_before_edit is not None:
            stack.frame_metadata = list(metadata_before_edit)
        pixel_size_before_edit = stack.state_backups.pop(
            "pixel_size_nm_before_edit", None
        )
        if pixel_size_before_edit is not None:
            stack.pixel_size_nm = float(pixel_size_before_edit)
        n_raw_frames = stack.processed["raw"].shape[0]
        if len(stack.frame_metadata) != n_raw_frames:
            raise ProcessingError(
                f"stack.processed['raw'] has {n_raw_frames} frames but the frame "
                f"metadata has {len(stack.frame_metadata)} entries, and there is no "
                "backup of the metadata from before frames were removed, so the raw "
                "data cannot be processed again. Load the original file instead."
            )
        stack.processed = {
            key: array
            for key, array in stack.processed.items()
            if not key.startswith("step_")
        }
        stack.masks = {
            key: mask
            for key, mask in stack.masks.items()
            if not key.startswith("step_")
        }

    def _warn_about_custom_steps(self) -> None:
        """Log one warning naming the custom steps in this pipeline, if any."""
        names = list(
            dict.fromkeys(
                step.name for step in self._steps if step.source.name == "custom"
            )
        )
        if names:
            logger.warning(
                "This pipeline uses custom steps (%s). Provenance records their "
                "names, functions and a hash of their code, but the results can "
                "only be reproduced with that code. For results others should "
                "reproduce, package them as a plugin (see 'Write your own plugin' "
                "in the processing docs).",
                ", ".join(names),
            )

    def _warn_about_editable_sources(self) -> None:
        """Log one warning naming packages installed in editable mode, if any."""
        editable_sources = list(
            dict.fromkeys(step.source for step in self._steps if step.source.editable)
        )
        if editable_sources:
            logger.warning(
                "Steps in this pipeline come from packages installed in editable "
                "mode (%s), so the versions recorded in the provenance may not "
                "match the code that ran. Install a release for results others "
                "should reproduce.",
                ", ".join(
                    f"{source.name} {source.version}" for source in editable_sources
                ),
            )

    def _finalise_provenance(self) -> None:
        """
        Add `keys_by_name`, `packages` and `custom_steps` to the processing provenance.

        This method iterates over all recorded steps in
        `stack.provenance["processing"]["steps"]` and builds a dictionary
        mapping each step name to a list of processed or mask keys in order
        of execution, the packages that supplied steps with their versions, and
        a list describing each custom step once.

        Side Effects
        ------------
        - Modifies `stack.provenance["processing"]["keys_by_name"]`.
        - Modifies `stack.provenance["processing"]["packages"]`.
        - Modifies `stack.provenance["processing"]["custom_steps"]`.
        """
        processing_provenance = self.stack.provenance["processing"]
        keys_by_name: dict[str, list[str]] = defaultdict(list)
        # playNano runs every pipeline, so it is listed even if every step is a plugin.
        playnano = registry.playnano_source()
        packages: dict[str, str | None] = {playnano.name: playnano.version}
        custom_steps: dict[str, dict[str, Any]] = {}
        for step_record in processing_provenance["steps"]:
            name = step_record["name"]
            if key := step_record.get("processed_key") or step_record.get("mask_key"):
                keys_by_name[name].append(key)
        # Steps kept from before a slice or an earlier run count too: they are
        # part of what made the data.
        all_steps = list(processing_provenance.get("earlier_steps") or [])
        all_steps += processing_provenance["steps"]
        for step_record in all_steps:
            name = step_record["name"]
            source = step_record.get("source")
            if source == "custom":
                if name not in custom_steps:
                    custom_steps[name] = {
                        "name": name,
                        "kind": step_record.get("step_type"),
                        "function": step_record.get("function"),
                        "version": step_record.get("version"),
                        "code_sha256": step_record.get("code_sha256"),
                    }
            elif source is not None:
                packages.setdefault(source, step_record.get("source_version"))
        processing_provenance["keys_by_name"] = dict(keys_by_name)
        processing_provenance["packages"] = packages
        processing_provenance["custom_steps"] = list(custom_steps.values())

    # -------------------------------------------------------------------------
    # Step dispatch and resolution
    # -------------------------------------------------------------------------

    def _run_single_step(
        self,
        step_idx: int,
        step_name: str,
        kwargs: dict[str, Any],
        arr: np.ndarray,
        mask: Optional[np.ndarray],
        resolved: Optional[tuple[str, Any, StepSource]] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Execute a single pipeline step based on its resolved type.

        Parameters
        ----------
        step_idx : int
            1-based index of the current step.
        step_name : str
            Name of the step to execute.
        kwargs : dict
            Keyword arguments to pass to the step function.
        arr : np.ndarray
            Current working array.
        mask : np.ndarray or None
            Current mask array or None.
        resolved : tuple of (str, callable, StepSource), optional
            The step's kind, function and source, found when it was added. Looked
            up again if not given.

        Returns
        -------
        tuple
            Tuple of (updated array, updated mask). Mask is None for non-mask
            steps.

        Raises
        ------
        playnano.errors.ProcessingError
            If the step fails, naming the step; the original error is the
            ``__cause__``.

        Notes
        -----
        - Resolves the step with :func:`playnano.processing.registry.resolve_step`
          if ``resolved`` is not given.
        - Logs execution start and provenance information.
        - Delegates execution to specialized `_handle_*` functions based on type.
        """
        logger.info(f"[processing] Step {step_idx}: '{step_name}' with args {kwargs}")
        step_record = self._init_step_record(step_idx, step_name, kwargs)

        if resolved is None:
            resolved = self._resolve_step_with_logging(step_idx, step_name)
        step_type, fn, source = resolved
        step_record["step_type"] = step_type
        step_record["version"] = self._get_step_version(fn)
        step_record.update(source.as_record())
        step_record["function_module"] = getattr(fn, "__module__", None)
        if source.name == "custom":
            step_record["function"] = _function_name(fn)
            step_record["code_sha256"] = _code_sha256(fn)

        try:
            return self._dispatch_step(
                step_type, step_idx, step_name, fn, arr, mask, step_record, kwargs
            )
        except ProcessingError:
            raise
        except Exception as e:
            raise ProcessingError(f"Step '{step_name}' failed: {e}") from e

    def _dispatch_step(
        self, step_type, step_idx, step_name, fn, arr, mask, step_record, kwargs
    ):
        """Call the handler for ``step_type``; see :meth:`_run_single_step`."""
        if step_type == "clear":
            return self._handle_clear_step(step_record, arr)
        elif step_type == "mask":
            return self._handle_mask_step(
                step_idx, step_name, fn, arr, mask, step_record
            )
        elif step_type == "filter":
            return self._handle_filter_step(
                step_idx, step_name, fn, arr, mask, step_record, kwargs
            )
        elif step_type == "video_processing":
            return self._handle_video_filter_step(
                step_idx, step_name, fn, arr, mask, step_record, kwargs
            )
        elif step_type == "stack_edit":
            return self._handle_stack_edit_step(
                step_idx, step_name, fn, arr, step_record, kwargs, mask=mask
            )
        else:
            raise ValueError(f"Unrecognized step type '{step_type}' for '{step_name}'.")

    def _init_step_record(
        self, step_idx: int, step_name: str, kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Initialize a provenance dictionary for a processing step.

        Parameters
        ----------
        step_idx : int
            The 1-based step index.
        step_name : str
            Name of the step.
        kwargs : dict
            Parameters passed to the step.

        Returns
        -------
        dict
            A dictionary with fields 'index', 'name', 'params', and 'timestamp'.
        """
        return {
            "index": step_idx,
            "name": step_name,
            "params": kwargs,
            "timestamp": utc_now_iso(),
        }

    def _resolve_step_with_logging(
        self, step_idx: int, step_name: str
    ) -> tuple[str, Any, StepSource]:
        """
        Look up a step with the registry, logging the error if it fails.

        Parameters
        ----------
        step_idx : int
            The 1-based index of the step within the pipeline.
        step_name : str
            Name of the step to resolve.

        Returns
        -------
        tuple
            The step's kind, function (None for ``"clear"``) and source, from
            :func:`playnano.processing.registry.resolve_step` with this
            pipeline's custom steps.

        Raises
        ------
        ValueError
            If the step name is not recognised.
        """
        try:
            return registry.resolve_step(step_name, self._custom_steps)
        except Exception as e:
            logger.error(f"Failed to resolve step {step_idx}: {step_name}: {e}")
            raise

    def _get_step_version(self, fn) -> Optional[str]:
        """
        Return the version of a step's function.

        The same rule applies to built-in steps, plugins and custom steps; the
        version of the package that supplied the step is recorded separately as
        ``source_version``.

        Parameters
        ----------
        fn : callable or None
            Step function.

        Returns
        -------
        str or None
            The function's ``__version__`` (set by
            :func:`~playnano.utils.decorators.versioned_filter`), or None.
        """
        return getattr(fn, "__version__", None)

    # -------------------------------------------------------------------------
    # Step handlers (all with detailed docstrings)
    # -------------------------------------------------------------------------

    def _handle_clear_step(
        self, step_record: dict[str, Any], arr: np.ndarray
    ) -> Tuple[np.ndarray, None]:
        """
        Handle a 'clear' step in the processing pipeline safely.

        This step clears the current mask but does not modify the working array.
        Returns the array currently being processed (arr), not stack.data.

        Parameters
        ----------
        step_record : dict
            Provenance dictionary for this step.
        arr : np.ndarray
            Current working array in the pipeline.

        Returns
        -------
        tuple
            (arr, None)
            - arr : np.ndarray
                The array currently being processed (unchanged).
            - None :
                Indicates that the mask has been cleared.

        Side Effects
        ------------
        - Appends the step record to `stack.provenance["processing"]["steps"]`.
        """
        step_record["mask_cleared"] = True
        self._record_step(step_record)
        return arr, None

    def _handle_mask_step(
        self,
        step_idx: int,
        step_name: str,
        fn,
        arr: np.ndarray,
        mask: Optional[np.ndarray],
        step_record: dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute a new mask or overlay with previous masks.

        Parameters
        ----------
        step_idx : int
            Index of the step.
        step_name : str
            Step name.
        fn : callable
            Mask-generating function.
        arr : np.ndarray
            Current array.
        mask : np.ndarray or None
            Current mask.
        step_record : dict
            Step provenance dictionary.

        Returns
        -------
        tuple
            (arr, new_mask)

        Side Effects
        ------------
        - Updates `stack.masks` with new mask.
        - Updates step record with 'mask_key' and 'mask_summary'.
        """
        new_mask = self.stack._execute_mask_step(fn, arr, **step_record["params"])
        if mask is None:
            key = f"step_{step_idx}_{step_name}"
            self.stack.masks[key] = new_mask.copy()
        else:
            combined = np.logical_or(mask, new_mask)
            try:
                last_mask_key = list(self.stack.masks)[-1]
                last_mask_part = "_".join(last_mask_key.split("_")[2:])
            except IndexError:
                last_mask_part = "overlay"
                logger.warning(
                    "No previous mask found when overlaying; using 'overlay'"
                )
            key = f"step_{step_idx}_{last_mask_part}_{step_name}"
            self.stack.masks[key] = combined.copy()
            new_mask = combined

        step_record["mask_key"] = key
        step_record["mask_summary"] = {
            "shape": new_mask.shape,
            "dtype": str(new_mask.dtype),
        }
        self._record_step(step_record)
        return arr, new_mask

    def _warn_missing_frame_metadata(self, step_name: str, fn) -> None:
        """
        Warn if frames lack metadata keys the filter declares it reads.

        Filters declare the keys with
        :func:`~playnano.afm_stack.uses_frame_metadata`. A key is often missing
        because the stack was reloaded from a format that does not keep it,
        such as OME-TIFF.

        Parameters
        ----------
        step_name : str
            Name of the filter step.
        fn : callable
            The filter function.
        """
        n_frames = len(self.stack.frame_metadata)
        for key in getattr(fn, "frame_metadata_keys", ()):
            missing = sum(key not in metadata for metadata in self.stack.frame_metadata)
            if missing:
                logger.warning(
                    "Step '%s' reads '%s' from each frame's metadata, but %d of %d "
                    "frames do not have it, so the step may not work as intended "
                    "on them. Some formats do not keep all frame metadata (OME-TIFF "
                    "keeps only times and pixel sizes); load the original file or "
                    "an NPZ or HDF5 bundle.",
                    step_name,
                    key,
                    missing,
                    n_frames,
                )

    def _handle_filter_step(
        self,
        step_idx: int,
        step_name: str,
        fn,
        arr: np.ndarray,
        mask: Optional[np.ndarray],
        step_record: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Execute a 'filter' step: built in, plugin or custom.

        Parameters
        ----------
        step_idx : int
            Index of the step within the pipeline.
        step_name : str
            Name of the filter function being executed.
        fn : callable
            The filter function to apply.
        arr : np.ndarray
            Input 3D image stack or 2D frame array.
        mask : np.ndarray or None
            Any masks present in the pipeline, not used but passed.
        step_record : dict
            Provenance record to update.
        kwargs : dict
            Additional keyword arguments for the filter function.

        Returns
        -------
        tuple
            (updated array, mask unchanged)
        """
        # Record the function that actually runs: with a mask active, a filter
        # that has a masked version runs that instead, with its own version.
        masked_fn = masked_variant(step_name, mask)
        step_record["masked"] = masked_fn is not None
        if masked_fn is not None:
            step_record["masked_function"] = getattr(masked_fn, "__name__", None)
            step_record["version"] = self._get_step_version(masked_fn)
            step_record["function_module"] = getattr(masked_fn, "__module__", None)
        if masked_fn is None:
            self._warn_missing_frame_metadata(step_name, fn)
        new_arr = self.stack._execute_filter_step(fn, arr, mask, step_name, **kwargs)
        safe_name = step_name.replace(" ", "_")
        proc_key = f"step_{step_idx}_{safe_name}"
        self.stack.processed[proc_key] = new_arr.copy()
        step_record["processed_key"] = proc_key
        step_record["output_summary"] = {
            "shape": new_arr.shape,
            "dtype": str(new_arr.dtype),
        }
        self._record_step(step_record)
        return new_arr, mask

    def _handle_video_filter_step(
        self,
        step_idx: int,
        step_name: str,
        fn,
        arr: np.ndarray,
        mask: Optional[np.ndarray],
        step_record: dict[str, Any],
        kwargs: dict[str, Any],
    ) -> Tuple[np.ndarray, Optional[dict]]:
        """
        Execute a 'video_processing' step: built in, plugin or custom.

        This function runs filters that apply to and return a 3D numpy array and
        creates a new array for all frames. If the step changes the frame size,
        or is ``align_frames`` or ``rolling_frame_align``, the active mask no
        longer matches the data: it is cleared with a warning and the step record
        gets ``mask_cleared: True``.

        Parameters
        ----------
        step_idx : int
            Index of the step within the pipeline.
        step_name : str
            Name of the filter function being executed.
        fn : callable
            The video filter function (built in or plugin) to apply.
        arr : np.ndarray
            Input 3D image stack or 2D frame array.
        mask : np.ndarray or None
            Any masks present in the pipeline, not used but passed.
        step_record : dict
            Provenance record to update.
        kwargs : dict
            Additional keyword arguments for the filter function.

        Returns
        -------
        new_arr : np.ndarray
            The filtered array.
        mask : np.ndarray or None
            The mask, or None if it was cleared.

        Notes
        -----
        Video processing steps do not use the mask. Their output metadata is not
        returned but is saved in provenance as a side effect.
        """
        result = self.stack._execute_video_processing_step(fn, arr, **kwargs)
        if isinstance(result, tuple) and len(result) == 2:
            new_arr, metadata = result
        else:
            new_arr, metadata = result, {}
        new_arr = _checked_video_output(new_arr, arr.shape[0], step_name)

        if mask is not None:
            height_before, width_before = arr.shape[1:]
            height_after, width_after = new_arr.shape[1:]
            if (height_after, width_after) != (height_before, width_before):
                change = (
                    f"changed the frame size from {height_before} x {width_before} "
                    f"to {height_after} x {width_after}"
                )
                self._record_mask_cleared(step_idx, step_name, change, step_record)
                mask = None
            elif step_name in _MOVES_CONTENT:
                change = "aligned the frames"
                self._record_mask_cleared(step_idx, step_name, change, step_record)
                mask = None

        proc_key = f"step_{step_idx}_{step_name}"
        self.stack.processed[proc_key] = new_arr.copy()

        step_record["processed_key"] = proc_key
        step_record["metadata"] = metadata
        step_record["output_summary"] = {
            "shape": new_arr.shape,
            "dtype": str(new_arr.dtype),
        }

        self._record_step(step_record)
        return new_arr, mask

    def _handle_stack_edit_step(
        self,
        step_idx: int,
        step_name: str,
        fn,
        arr: np.ndarray,
        step_record: dict[str, Any],
        kwargs: dict[str, Any],
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Execute a 'stack_edit' step.

        If the step is not 'drop_frames', its function is given the current
        frames and returns the indices to drop, which are passed to
        'drop_frames' so every edit is recorded the same way. The active mask is
        cleared, with a warning if there was one.

        Parameters
        ----------
        step_idx : int
        step_name : str
        fn : callable
        arr : np.ndarray
            The frames as left by the previous step.
        step_record : dict
        kwargs : dict
        mask : np.ndarray or None, optional
            The active mask.

        Returns
        -------
        tuple
            (arr after edit, None)

        Raises
        ------
        TypeError
            If a non-drop_frames stack_edit does not return a list or array of indices.
        """
        if step_name == "drop_frames":
            new_arr = self.stack._execute_stack_edit_step(fn, arr, **kwargs)
            delegated_to = None
        else:
            indices_to_drop = fn(arr, **kwargs)
            if not isinstance(indices_to_drop, (list, np.ndarray)):
                raise TypeError(
                    f"Stack edit '{step_name}' must return list or array of indices, "
                    f"got {type(indices_to_drop).__name__}"
                )
            delegated_to = "drop_frames"
            drop_fn = registry.STACK_EDIT_MAP[delegated_to]
            new_arr = self.stack._execute_stack_edit_step(
                drop_fn, arr, indices_to_drop=indices_to_drop
            )

        proc_key = f"step_{step_idx}_drop_frames"
        self.stack.processed[proc_key] = new_arr.copy()
        step_record["processed_key"] = proc_key
        step_record["output_summary"] = {
            "stack_edit_function_used": step_name,
            "delegated_to": delegated_to,
            "shape": new_arr.shape,
            "dtype": str(new_arr.dtype),
        }
        if mask is not None:
            self._record_mask_cleared(
                step_idx, step_name, "removed frames", step_record
            )
        self._record_step(step_record)
        return new_arr, None

    def _record_mask_cleared(
        self, step_idx: int, step_name: str, change: str, step_record: dict[str, Any]
    ) -> None:
        """
        Warn that a step made the active mask stale, and mark its record.

        The caller drops the mask itself (``mask = None``); stack edits always
        return no mask.

        Parameters
        ----------
        step_idx : int
            Index of the step.
        step_name : str
            Name of the step.
        change : str
            What the step did, for the warning, for example ``"removed frames"``.
        step_record : dict
            The step's provenance record; gets ``mask_cleared: True``.
        """
        logger.warning(
            "Step %d '%s' %s, so the active mask no longer matches the data and "
            "was cleared. Add a mask after this step if later filters need one.",
            step_idx,
            step_name,
            change,
        )
        step_record["mask_cleared"] = True

    # -------------------------------------------------------------------------
    # Provenance recording
    # -------------------------------------------------------------------------

    def _record_step(self, step_record: dict[str, Any]) -> None:
        """
        Append a step record to the processing provenance.

        Parameters
        ----------
        step_record : dict
            Metadata dictionary describing the executed step.

        Side Effects
        ------------
        - Updates `stack.provenance["processing"]["steps"]`.
        """
        self.stack.provenance["processing"]["steps"].append(step_record)
