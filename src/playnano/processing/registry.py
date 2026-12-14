"""
The registry of processing steps: built-in steps and installed plugins.

Every part of playNano that looks up a step by name (the processing pipeline,
the CLI and its wizard, and the ``feature_detection`` analysis module) uses
:func:`resolve_step`, so they all find the same steps in the same order.

A step has a *kind*, which says what it does and how the pipeline runs it:

- ``"clear"``: removes the current mask;
- ``"mask"``: makes a boolean mask from each frame;
- ``"filter"``: changes each 2D frame;
- ``"video_processing"``: changes the whole stack at once;
- ``"stack_edit"``: removes frames.

It also has a *source*, which says where it came from: ``"playnano"`` for
built-in steps, the name of the installed package for plugins, and
``"custom"`` for functions given to a pipeline with ``fn=``. Plugins follow the
same rules as built-in steps of their kind.
"""

from __future__ import annotations

import functools
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import metadata
from typing import Any

from playnano.processing import (
    filters,
    mask_generators,
    masked_filters,
    stack_edit,
    video_processing,
)

logger = logging.getLogger(__name__)

# Step names claimed by more than one package, filled by load_plugins(): step name
# to the names of the packages that add it ("playnano" for a built-in step).
_PLUGIN_CLASHES: dict[str, list[str]] = {}

# Built-in steps, by kind.
FILTER_MAP = filters.register_filters()
MASK_MAP = mask_generators.register_masking()
MASK_FILTERS_MAP = masked_filters.register_mask_filters()
VIDEO_FILTER_MAP = video_processing.register_video_processing()
STACK_EDIT_MAP = stack_edit.register_stack_edit_processing()

#: Entry point groups that add processing steps, and the kind of step each adds.
PLUGIN_GROUPS = {
    "playnano.filters": "filter",
    "playnano.video_processing": "video_processing",
}

#: The kinds of step that :func:`resolve_step` returns.
STEP_KINDS = ("clear", "mask", "filter", "video_processing", "stack_edit")


@dataclass(frozen=True)
class StepSource:
    """
    Where a step came from, for provenance.

    Parameters
    ----------
    name : str
        ``"playnano"`` for built-in steps, the installed package's name for
        plugins (the top-level module if the entry point has no package), or
        ``"custom"`` for steps given to a pipeline with ``fn=``.
    version : str or None
        The package's version, or None if it is not known.
    editable : bool
        True if a plugin's package is installed in editable mode
        (``pip install -e``), in which case the code that ran may not match
        ``version``. Always False for playNano's own steps.
    """

    name: str
    version: str | None
    editable: bool = False

    def as_record(self) -> dict[str, Any]:
        """
        Return the fields this source adds to a step record.

        Returns
        -------
        dict
            ``"source"`` and ``"source_version"``, and ``"source_editable":
            True`` for an editable install.
        """
        record: dict[str, Any] = {"source": self.name, "source_version": self.version}
        if self.editable:
            record["source_editable"] = True
        return record


#: The source of steps given to a pipeline with ``fn=``.
CUSTOM_SOURCE = StepSource("custom", None)


@dataclass(frozen=True)
class PluginStep:
    """
    A step registered by an installed package under a playNano entry point group.

    Parameters
    ----------
    name : str
        The step name.
    kind : str
        ``"filter"`` or ``"video_processing"``, from the entry point group.
    entry_point : importlib.metadata.EntryPoint
        The entry point, loaded when the step is used.
    source : StepSource
        The package that registered the entry point.
    """

    name: str
    kind: str
    entry_point: metadata.EntryPoint
    source: StepSource


def _is_editable(distribution: metadata.Distribution | None) -> bool:
    """
    Return True if a distribution is installed in editable mode.

    Parameters
    ----------
    distribution : importlib.metadata.Distribution or None
        The installed package.

    Returns
    -------
    bool
        Whether its ``direct_url.json`` has ``dir_info.editable`` set (see
        PEP 610). False if there is no distribution or no such file.
    """
    if distribution is None:
        return False
    try:
        direct_url_text = distribution.read_text("direct_url.json")
    except Exception:
        return False
    if not direct_url_text:
        return False
    try:
        direct_url = json.loads(direct_url_text)
    except ValueError:
        return False
    return bool(direct_url.get("dir_info", {}).get("editable", False))


@functools.cache
def playnano_source() -> StepSource:
    """
    Return the source of built-in steps: playNano itself.

    Returns
    -------
    StepSource
        ``"playnano"`` with ``playnano.__version__``. Never marked editable:
        only plugins are, so a development install of playNano does not warn
        on every run.
    """
    from playnano import __version__

    return StepSource("playnano", __version__)


def _entry_point_source(entry_point: metadata.EntryPoint) -> StepSource:
    """
    Return the package that registered an entry point.

    Parameters
    ----------
    entry_point : importlib.metadata.EntryPoint
        The entry point.

    Returns
    -------
    StepSource
        The package's name and version. If the entry point has no package, the
        top-level module its function is in, with no version.
    """
    distribution = getattr(entry_point, "dist", None)
    if distribution is None:
        module_name = entry_point.value.split(":")[0].strip()
        return StepSource(module_name.split(".")[0], None)
    name = distribution.metadata["Name"] or getattr(distribution, "name", None)
    return StepSource(
        name or "unknown", distribution.version, _is_editable(distribution)
    )


def builtin_step_names() -> set[str]:
    """
    Return the names of the built-in steps, including ``"clear"``.

    Returns
    -------
    set of str
        Names of built-in masks, filters, video processing steps and stack
        edits. Masked filters are not steps of their own: they run in place of
        their filter while a mask is active.
    """
    return {"clear", *MASK_MAP, *FILTER_MAP, *VIDEO_FILTER_MAP, *STACK_EDIT_MAP}


@functools.cache
def load_plugins() -> dict[str, PluginStep]:
    """
    Find the processing steps added by installed packages.

    The ``playnano.filters`` and ``playnano.video_processing`` entry point
    groups are read once; call ``load_plugins.cache_clear()`` to read them
    again. The steps' functions are imported only when a step is used.

    Returns
    -------
    dict
        Step name to :class:`PluginStep`.

    Notes
    -----
    A plugin with the name of a built-in step, or a name that two packages add,
    is left out and logged once as a warning. Using that step name then raises
    (see :func:`resolve_step`); every other step still works, so one stale or
    badly named plugin does not stop every pipeline.
    """
    builtin_names = builtin_step_names()
    plugins: dict[str, PluginStep] = {}
    _PLUGIN_CLASHES.clear()
    for group, kind in PLUGIN_GROUPS.items():
        for entry_point in metadata.entry_points(group=group):
            source = _entry_point_source(entry_point)
            step_name = entry_point.name
            if step_name in builtin_names:
                _PLUGIN_CLASHES.setdefault(step_name, ["playnano"]).append(source.name)
                continue
            earlier = plugins.get(step_name)
            if earlier is not None and earlier.entry_point == entry_point:
                continue
            if earlier is not None:
                _PLUGIN_CLASHES[step_name] = [earlier.source.name, source.name]
                del plugins[step_name]
                continue
            if step_name in _PLUGIN_CLASHES:
                _PLUGIN_CLASHES[step_name].append(source.name)
                continue
            plugins[step_name] = PluginStep(step_name, kind, entry_point, source)
    for step_name, package_names in _PLUGIN_CLASHES.items():
        logger.warning(_clash_message(step_name, package_names))
    return plugins


def _quoted_names(names: list[str]) -> str:
    """
    Join names as ``'a'``, ``'a' and 'b'`` or ``'a', 'b' and 'c'``.

    Parameters
    ----------
    names : list of str
        The names, at least one.

    Returns
    -------
    str
        The quoted names in one phrase.
    """
    quoted = [f"'{name}'" for name in names]
    if len(quoted) == 1:
        return quoted[0]
    return ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _clash_message(step_name: str, package_names: list[str]) -> str:
    """
    Return the message for a step name that more than one package adds.

    Parameters
    ----------
    step_name : str
        The step name.
    package_names : list of str
        The packages that add it, ``"playnano"`` first for a built-in step. A
        package can appear more than once (a step in both plugin groups).

    Returns
    -------
    str
        A message naming each package once and saying what to do.
    """
    is_builtin = package_names[0] == "playnano"
    plugin_packages = list(
        dict.fromkeys(package_names[1:] if is_builtin else package_names)
    )
    quoted = _quoted_names(plugin_packages)
    one_package = len(plugin_packages) == 1
    if is_builtin:
        return (
            f"The step '{step_name}' is a built-in playNano step, but {quoted} "
            f"{'adds' if one_package else 'add'} a step with that name, so it "
            "cannot be used. A plugin cannot replace a built-in step: uninstall "
            f"{'that package' if one_package else 'those packages'} or ask "
            f"{'its' if one_package else 'their'} authors to rename the step."
        )
    if one_package:
        return (
            f"The package {quoted} adds more than one step called '{step_name}', "
            "so it cannot be used. Ask its authors to rename one of them."
        )
    return (
        f"The packages {quoted} each add a step called '{step_name}', so it "
        "cannot be used. Uninstall all but one of them."
    )


def clash_message(name: str) -> str | None:
    """
    Return why a step name cannot be used, if more than one package adds it.

    Parameters
    ----------
    name : str
        The step name.

    Returns
    -------
    str or None
        The message :func:`resolve_step` raises for the name (see
        :func:`load_plugins`), or None if the name has no clash.
    """
    load_plugins()
    package_names = _PLUGIN_CLASHES.get(name)
    return _clash_message(name, package_names) if package_names else None


def _load_plugin_function(plugin: PluginStep) -> Callable:
    """
    Import a plugin step's function.

    Parameters
    ----------
    plugin : PluginStep
        The plugin step.

    Returns
    -------
    callable
        The step's function.

    Raises
    ------
    ImportError
        If the entry point cannot be loaded. The message names the package and
        suggests reinstalling it; the original error is the ``__cause__``.
    """
    try:
        return plugin.entry_point.load()
    except Exception as error:
        raise ImportError(
            f"Could not load step '{plugin.name}' from the package "
            f"'{plugin.source.name}' ({plugin.entry_point.value}): {error}. "
            f"Try reinstalling it: pip install --force-reinstall "
            f"{plugin.source.name}"
        ) from error


def step_names() -> list[str]:
    """
    Return the names of all steps: built in, plugins and ``"clear"``.

    Returns
    -------
    list of str
        Sorted step names, for messages and the CLI. Names that more than one
        package adds are left out: they cannot be used (see :func:`clash_message`).
    """
    plugins = load_plugins()
    return sorted((builtin_step_names() | set(plugins)) - set(_PLUGIN_CLASHES))


def resolve_step(
    name: str, custom: Mapping[str, tuple[str, Callable]] | None = None
) -> tuple[str, Callable | None, StepSource]:
    """
    Find a step by name: its kind, its function and where it came from.

    Steps are looked up in this order: ``"clear"``, built-in masks, ``custom``,
    built-in filters, filter plugins, built-in video processing steps, video
    processing plugins and built-in stack edits. A name that a plugin shares
    with a built-in step or another plugin raises (see :func:`load_plugins`),
    and a pipeline does not accept a custom step with the name of a built-in
    step or plugin.

    Parameters
    ----------
    name : str
        The step name, for example ``"remove_plane"``.
    custom : mapping, optional
        A pipeline's custom steps (added with ``fn=``): step name to
        ``(kind, function)``.

    Returns
    -------
    kind : str
        One of ``"clear"``, ``"mask"``, ``"filter"``, ``"video_processing"`` and
        ``"stack_edit"``.
    function : callable or None
        The step's function; None for ``"clear"``.
    source : StepSource
        Where the step came from.

    Raises
    ------
    ValueError
        If no step has that name (the message lists the step names), or more
        than one package adds it (see :func:`load_plugins`).
    ImportError
        If a plugin step cannot be loaded.
    """
    plugins = load_plugins()
    if (message := clash_message(name)) is not None:
        raise ValueError(message)
    if name == "clear":
        return "clear", None, playnano_source()
    if name in MASK_MAP:
        return "mask", MASK_MAP[name], playnano_source()
    if custom and name in custom:
        kind, function = custom[name]
        return kind, function, CUSTOM_SOURCE
    if name in FILTER_MAP:
        return "filter", FILTER_MAP[name], playnano_source()
    plugin = plugins.get(name)
    if plugin is not None and plugin.kind == "filter":
        return "filter", _load_plugin_function(plugin), plugin.source
    if name in VIDEO_FILTER_MAP:
        return "video_processing", VIDEO_FILTER_MAP[name], playnano_source()
    if plugin is not None and plugin.kind == "video_processing":
        return "video_processing", _load_plugin_function(plugin), plugin.source
    if name in STACK_EDIT_MAP:
        return "stack_edit", STACK_EDIT_MAP[name], playnano_source()
    raise ValueError(
        f"Unrecognized step '{name}'. Available steps: {', '.join(step_names())} "
        "('clear' removes the current mask)."
    )


def is_step(name: str) -> bool:
    """
    Return True if a name is a built-in step or an installed plugin that can be used.

    Parameters
    ----------
    name : str
        The step name.

    Returns
    -------
    bool
        Whether :func:`resolve_step` would find it, without loading plugins'
        code: False for a name that more than one package adds (see
        :func:`clash_message`). Custom steps are not included.
    """
    plugins = load_plugins()
    if name in _PLUGIN_CLASHES:
        return False
    return name in builtin_step_names() or name in plugins
