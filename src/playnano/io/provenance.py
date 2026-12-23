"""
Provenance files written beside exported files, and re-running them.

Every export (GIF, video, image sequence, OME-TIFF, NPZ and HDF5) also writes
``<name>_provenance.yaml`` next to the output (inside the folder for an image
sequence), unless turned off (``write_provenance=False``, or
``--no-provenance``). It is written to be read by people first: the input file
and its SHA-256 hash, the processing and analysis steps, the exported files and
their settings, and the software versions, with the full record for software
under ``details`` at the end.

Its ``filters`` and ``analysis`` lists have the same layout as a processing file
and an analysis file, so the provenance file can be given to
``--processing-file`` and ``--analysis-file`` to re-run the workflow;
``playnano reproduce`` prints the commands (see :func:`rerun_commands`).

Exports with the same name share one file: an export adds itself to the
``outputs`` list of an existing provenance file when the input, channel, frames,
processing and analysis are the same; otherwise the file is replaced, with a
warning.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import shlex
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from playnano.io.render_utils import DEFAULT_FONT_SCALE
from playnano.utils.io_utils import make_json_safe
from playnano.utils.system_info import gather_environment_info
from playnano.utils.time_utils import utc_now_iso

logger = logging.getLogger(__name__)

#: Version of the provenance file layout; increased when fields change meaning.
SCHEMA_VERSION = 1

#: Suffix of provenance file names, as in ``<name>_provenance.yaml``.
SIDECAR_SUFFIX = "_provenance.yaml"

# Export formats, grouped by the ``playnano process`` option that makes them.
_BUNDLE_FORMATS = ("tif", "npz", "h5")
_VIDEO_FORMATS = ("mp4", "avi")
_SEQUENCE_FORMATS = ("png", "jpg", "jpeg")

# Export settings that ``playnano process`` takes as options: (setting, option).
_SETTING_OPTIONS = (
    ("cmap", "--cmap"),
    ("zmin", "--zmin"),
    ("zmax", "--zmax"),
    ("fps", "--fps"),
)

#: Folder that the commands from :func:`rerun_commands` write to, so a re-run
#: never writes over the files it re-makes.
RERUN_OUTPUT_FOLDER = "reproduced"

_HASH_CHUNK_BYTES = 1024 * 1024

# Hashes of input files, by (path, size, modification time), so several
# exports of one stack read a large input file once.
_input_hash_cache: dict[tuple[str, int, int], str] = {}


def file_sha256(path: str | Path) -> str:
    """
    Return the SHA-256 hash of a file, read in chunks.

    Parameters
    ----------
    path : str or pathlib.Path
        The file.

    Returns
    -------
    str
        The hexadecimal digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input_sha256(path: Path) -> str:
    """
    Return an input file's SHA-256 hash, reading it only if it has changed.

    Parameters
    ----------
    path : pathlib.Path
        The input file.

    Returns
    -------
    str
        The hexadecimal digest.
    """
    status = path.stat()
    cache_key = (str(path.resolve()), status.st_size, status.st_mtime_ns)
    if cache_key not in _input_hash_cache:
        _input_hash_cache[cache_key] = file_sha256(path)
    return _input_hash_cache[cache_key]


def _is_frame_file(path: Path) -> bool:
    """
    Return True if a file in a folder input is an AFM frame that playNano reads.

    Parameters
    ----------
    path : pathlib.Path
        A file directly inside the input folder.

    Returns
    -------
    bool
        True for ``.jpk`` and ``.spm`` files and numbered NanoScope files
        (``.001``, ``.002`` ...), the files the folder readers load.
    """
    suffix = path.suffix.lower()
    return suffix in (".jpk", ".spm") or (len(suffix) == 4 and suffix[1:].isdigit())


def describe_input(file_path: str | Path | None) -> dict[str, Any]:
    """
    Describe the file or folder a stack was loaded from.

    Parameters
    ----------
    file_path : str or pathlib.Path or None
        The stack's ``file_path``.

    Returns
    -------
    dict
        ``path``; for a file, ``size_bytes`` and ``sha256``; for a folder,
        ``size_bytes`` (the total) and ``files``, the name, size and SHA-256 of
        each AFM frame file directly in it (``.jpk``, ``.spm``, ``.001`` ...),
        sorted by name. Other files in the folder, such as exports written
        into it, are left out, so they don't change the record. If the path
        does not exist (a stack made in memory, or a file since moved), or is
        a folder with no frame files (a stack made in memory with
        ``file_path="."``), ``note`` says the hash was skipped.
    """
    if file_path is None:
        logger.info("The stack has no input file, so no input hash is recorded.")
        return {"path": None, "note": "no input file; hash skipped"}
    path = Path(file_path)
    description: dict[str, Any] = {"path": str(path.resolve())}
    if path.is_file():
        description["size_bytes"] = path.stat().st_size
        description["sha256"] = _input_sha256(path)
    elif path.is_dir():
        files = []
        for child in sorted(path.iterdir(), key=lambda item: item.name):
            if child.is_file() and _is_frame_file(child):
                files.append(
                    {
                        "name": child.name,
                        "size_bytes": child.stat().st_size,
                        "sha256": _input_sha256(child),
                    }
                )
        if not files:
            logger.info(
                "The input folder %s holds no AFM frame files, so no hash is "
                "recorded.",
                path,
            )
            description["note"] = "no AFM frame files in the folder; hash skipped"
            return description
        description["size_bytes"] = sum(entry["size_bytes"] for entry in files)
        description["files"] = files
    else:
        logger.info(
            "The input %s does not exist (any more), so its hash is not recorded.",
            path,
        )
        description["note"] = "input not found when exported; hash skipped"
    return description


def _describe_data(stack, raw: bool) -> dict[str, Any]:
    """
    Describe the frames that are exported: channel, pixel size, frames, times.

    Parameters
    ----------
    stack : AFMImageStack
        The stack.
    raw : bool
        True if the raw snapshot is exported rather than ``stack.data``.

    Returns
    -------
    dict
        ``channel``, ``pixel_size_nm``, ``pixel_size_y_nm`` (if frames record
        one), ``pixel_size_range_nm`` (if frames differ), ``n_frames``,
        ``frame_shape`` and ``time_range_s`` (first and last frame time, or
        None if the frames have no times), and ``raw``.
    """
    from playnano.io.render_utils import resolve_stack_data

    frames, frame_metadata_list, _ = resolve_stack_data(stack, raw)
    frame_pixel_sizes = [
        frame_metadata.get("frame_pixel_size_nm", stack.pixel_size_nm)
        for frame_metadata in frame_metadata_list
    ]
    frame_pixel_sizes_y = [
        frame_metadata["frame_pixel_size_y_nm"]
        for frame_metadata in frame_metadata_list
        if frame_metadata.get("frame_pixel_size_y_nm") is not None
    ]
    times = [
        frame_metadata.get("timestamp")
        for frame_metadata in frame_metadata_list
        if frame_metadata.get("timestamp") is not None
    ]
    description: dict[str, Any] = {
        "raw": bool(raw and "raw" in getattr(stack, "processed", {})),
        "channel": getattr(stack, "channel", None),
        "pixel_size_nm": stack.pixel_size_nm,
    }
    if frame_pixel_sizes_y:
        description["pixel_size_y_nm"] = frame_pixel_sizes_y[0]
    if (frame_pixel_sizes and len(set(frame_pixel_sizes)) > 1) or len(
        set(frame_pixel_sizes_y)
    ) > 1:
        description["pixel_size_range_nm"] = {
            "x": [min(frame_pixel_sizes), max(frame_pixel_sizes)],
            "y": (
                [min(frame_pixel_sizes_y), max(frame_pixel_sizes_y)]
                if frame_pixel_sizes_y
                else None
            ),
        }
    description["n_frames"] = int(frames.shape[0])
    description["frame_shape"] = [int(size) for size in frames.shape[1:]]
    description["time_range_s"] = [min(times), max(times)] if times else None
    return description


def build_export_provenance(
    stack, export_settings: dict[str, Any] | None
) -> dict[str, Any]:
    """
    Collect what is needed to trace an export back to its data and settings.

    Parameters
    ----------
    stack : AFMImageStack
        The exported stack.
    export_settings : dict or None
        How the data was exported, for example ``{"format": "gif", "cmap":
        "afm_brown", "fps": 5.0, "raw": False}``. None when no file is
        exported (see :meth:`~playnano.afm_stack.AFMImageStack.export_processing_log`).

    Returns
    -------
    dict
        JSON-safe fields: ``schema_version``, ``written_at`` (UTC),
        ``input`` (see :func:`describe_input`), ``data``
        (channel, pixel sizes, frame count, frame shape and time range),
        ``acquisition``, ``processing`` (steps, parameters, versions,
        ``packages`` and ``custom_steps``), ``analysis`` (only when analysis
        steps were run), ``environment`` (the software that processed the data,
        or the current software if the stack was not processed),
        ``export_environment`` (the software that wrote the export) and
        ``export_settings``.
    """
    settings = dict(export_settings or {})
    provenance = getattr(stack, "provenance", None) or {}
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "written_at": utc_now_iso(),
        "input": describe_input(getattr(stack, "file_path", None)),
        "data": _describe_data(stack, bool(settings.get("raw", False))),
        "acquisition": provenance.get("acquisition", {}),
        "processing": provenance.get("processing", {}),
    }
    analysis = provenance.get("analysis") or {}
    if analysis.get("steps"):
        # Only the steps: the results (per-frame arrays) are in the exported
        # data, and can be large.
        record["analysis"] = {"steps": analysis["steps"]}
    export_environment = gather_environment_info()
    record["environment"] = provenance.get("environment") or export_environment
    record["export_environment"] = export_environment
    record["export_settings"] = settings or None
    return _json_round_trip(record)


def _json_round_trip(value: Any) -> Any:
    """
    Return ``value`` as it reads back from JSON.

    Parameters
    ----------
    value : object
        Data to convert with :func:`~playnano.utils.io_utils.make_json_safe`;
        anything JSON still cannot store (such as paths) becomes a string.

    Returns
    -------
    object
        The data after writing and reading it as JSON.
    """
    return json.loads(json.dumps(make_json_safe(value), default=str))


def _describe_output(
    output_path: Path,
    export_settings: dict[str, Any],
    output_files: list[str] | None = None,
) -> dict:
    """
    Describe one exported file or image folder, with its hash.

    Parameters
    ----------
    output_path : pathlib.Path
        The exported file, or the folder of an image sequence.
    export_settings : dict
        The settings it was exported with; ``"format"`` is recorded on its own.
    output_files : list of str, optional
        For a folder, the names of the files this export wrote. Other files
        in the folder, such as images left from an earlier export, are not
        listed. If None, every file in the folder is listed.

    Returns
    -------
    dict
        ``file`` (name), ``format``, ``sha256`` (for a folder, ``files``: each
        image's name and hash) and ``export_settings``. The caller adds
        ``data`` and ``written_at``.
    """
    entry: dict[str, Any] = {
        "file": output_path.name,
        "format": export_settings.get("format"),
    }
    if output_path.is_dir():
        if output_files is None:
            images = sorted(
                image
                for image in output_path.iterdir()
                if image.is_file() and not image.name.endswith(SIDECAR_SUFFIX)
            )
        else:
            images = [output_path / name for name in output_files]
        entry["files"] = [
            {"file": image.name, "sha256": file_sha256(image)} for image in images
        ]
    else:
        entry["sha256"] = file_sha256(output_path)
    entry["export_settings"] = export_settings
    return entry


def sidecar_path(output_path: str | Path) -> Path:
    """
    Return the provenance file name for an exported file.

    Parameters
    ----------
    output_path : str or pathlib.Path
        The exported file, or the folder of an image sequence.

    Returns
    -------
    pathlib.Path
        ``<folder>/<stem>_provenance.yaml``, where the stem is the name without
        its extension (``stack.ome.tif`` gives ``stack_provenance.yaml``). For
        an image sequence folder, the file is inside the folder.
    """
    output_path = Path(output_path)
    if output_path.is_dir():
        return output_path / f"{output_path.name}{SIDECAR_SUFFIX}"
    name = output_path.name
    for double_extension in (".ome.tif", ".ome.tiff"):
        if name.lower().endswith(double_extension):
            stem = name[: -len(double_extension)]
            break
    else:
        stem = output_path.stem
    return output_path.parent / f"{stem}{SIDECAR_SUFFIX}"


class _ReadableDumper(yaml.SafeDumper):
    """A YAML writer that indents lists under their key."""

    def increase_indent(self, flow=False, indentless=False):
        """Indent list items under their key, as in the processing file docs."""
        return super().increase_indent(flow, False)


def _represent_list(dumper: yaml.SafeDumper, items: list) -> yaml.Node:
    """Write a list of plain values on one line, and other lists an item a line."""
    one_line = all(not isinstance(item, (dict, list)) for item in items)
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq", items, flow_style=one_line
    )


_ReadableDumper.add_representer(list, _represent_list)


def _to_yaml(value: dict[str, Any]) -> str:
    """
    Write data as YAML for people to read: keys in order, short lists on a line.

    Parameters
    ----------
    value : dict
        JSON-safe data.

    Returns
    -------
    str
        The YAML text.
    """
    return yaml.dump(
        value,
        Dumper=_ReadableDumper,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=100,
    )


def read_provenance_file(path: str | Path) -> dict[str, Any]:
    """
    Read a provenance file: a ``_provenance.yaml`` file or a processing log.

    Parameters
    ----------
    path : str or pathlib.Path
        A provenance file written beside an export, or a JSON file written by
        :meth:`~playnano.afm_stack.AFMImageStack.export_processing_log`.

    Returns
    -------
    dict
        Its contents.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not YAML or JSON holding a mapping.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Provenance file not found: {path}")
    try:
        contents = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path} is not a YAML or JSON file: {error}") from error
    if not isinstance(contents, dict):
        raise ValueError(f"{path} does not hold a provenance record.")
    return contents


def _section(contents: dict[str, Any], name: str) -> Any:
    """
    Return one part of a provenance record, wherever the file keeps it.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a record from
        :func:`build_export_provenance`.
    name : str
        ``"processing"``, ``"analysis"``, ``"acquisition"`` or ``"environment"``.

    Returns
    -------
    object
        The part from ``details`` in a provenance file, or from the top level of
        a record or processing log; None if there is none.
    """
    details = contents.get("details")
    if isinstance(details, dict) and name in details:
        return details[name]
    return contents.get(name)


def _rerun_steps(contents: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Return the processing step records to run again from the input, in order.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a provenance record.

    Returns
    -------
    list of dict
        ``earlier_steps`` (kept when a slice or a stack without raw data was
        processed again) followed by ``steps``. Steps already in the input
        file (``steps_in_input_file``) are not included.
    """
    processing = _section(contents, "processing") or {}
    return list(processing.get("earlier_steps") or []) + list(
        processing.get("steps") or []
    )


def _step_entry(step: dict[str, Any] | str) -> dict[str, Any]:
    """Return a step record as a processing-file entry: name and parameters."""
    if isinstance(step, str):
        return {"name": step}
    return {"name": step["name"], **(step.get("params") or {})}


def _is_custom(step: dict[str, Any]) -> bool:
    """Return True for a step record of a custom step (added with ``fn=``)."""
    return step.get("source") == "custom" or step.get("step_type") in (
        "custom",
        "custom_video",
    )


def custom_step_names(contents: dict[str, Any]) -> list[str]:
    """
    Return the custom steps a record's processing used, which cannot be re-run.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a provenance record.

    Returns
    -------
    list of str
        The names of steps added with ``fn=``, each once, in order.
    """
    return list(
        dict.fromkeys(
            step["name"] for step in _rerun_steps(contents) if _is_custom(step)
        )
    )


def workflow_from_provenance(contents: dict[str, Any]) -> dict[str, list]:
    """
    Return a record's steps as a processing file and an analysis file.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a provenance record.

    Returns
    -------
    dict
        ``filters``: each processing step's name and the parameters it was
        given, in order, as read by ``--processing-file``, including a
        ``select_frame_range`` step for a slice of the stack; custom steps are
        left out (see :func:`custom_step_names`), and so are steps already in
        the input file (a loaded OME-TIFF, NPZ or HDF5 file of processed
        data). ``analysis``, only when analysis was run: each analysis step's
        name and parameters, as read by ``--analysis-file``.

    Notes
    -----
    Only the parameters given when the steps were added are recorded, so a
    re-run uses the installed version's defaults for the others.
    """
    workflow: dict[str, list] = {
        "filters": [
            _step_entry(step) for step in _rerun_steps(contents) if not _is_custom(step)
        ]
    }
    analysis = _section(contents, "analysis") or {}
    if isinstance(analysis, dict) and analysis.get("steps"):
        workflow["analysis"] = [
            {"name": step["name"], **(step.get("params") or {})}
            for step in analysis["steps"]
        ]
    return workflow


def package_differences(contents: dict[str, Any]) -> list[str]:
    """
    Say which packages that supplied steps are missing or at another version.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a provenance record.

    Returns
    -------
    list of str
        One message for each package in the processing's ``packages`` that is
        not installed here or is installed at another version; empty if all
        match.
    """
    from playnano import __version__ as playnano_version

    packages = (_section(contents, "processing") or {}).get("packages") or {}
    messages = []
    for package_name, recorded_version in packages.items():
        if package_name == "playnano":
            installed_version = playnano_version
        else:
            try:
                installed_version = metadata.version(package_name)
            except metadata.PackageNotFoundError:
                installed_version = None
        if installed_version is None:
            if recorded_version is None:
                # A plugin module that is not an installed package has no
                # version and nothing to pip install: check it can be imported.
                if importlib.util.find_spec(package_name) is None:
                    messages.append(
                        f"{package_name} supplied steps but cannot be imported."
                    )
                continue
            messages.append(
                f"{package_name} supplied steps but is not installed: "
                f'pip install "{package_name}=={recorded_version}"'
            )
        elif recorded_version is not None and installed_version != recorded_version:
            messages.append(
                f"{package_name} {recorded_version} made the data, but "
                f"{installed_version} is installed; results may differ."
            )
    return messages


def _name_without_extension(output: dict[str, Any]) -> str:
    """Return an exported file's name without its extension."""
    name = output["file"]
    if output.get("format") in _SEQUENCE_FORMATS:
        return name  # an image folder's name has no extension, but may have dots
    if name.lower().endswith((".ome.tiff", ".ome.tif")):
        return name[: name.lower().rindex(".ome.tif")]
    return Path(name).stem


def _output_name(output: dict[str, Any]) -> str:
    """Return an exported file's name without extensions or ``_filtered``."""
    name = _name_without_extension(output)
    return name[: -len("_filtered")] if name.endswith("_filtered") else name


def _processed_outputs(contents: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a record's outputs of processed data (exports of raw data left out)."""
    return [
        output
        for output in contents.get("outputs") or []
        if not (output.get("data") or {}).get("raw")
    ]


def _recorded_channel(contents: dict[str, Any]) -> str:
    """Return the channel a record's data came from."""
    candidates = [contents.get("channel"), (contents.get("data") or {}).get("channel")]
    candidates += [
        (output.get("data") or {}).get("channel")
        for output in contents.get("outputs") or []
    ]
    return next((channel for channel in candidates if channel), "height_trace")


def _rendered_settings(contents: dict[str, Any]) -> dict[str, Any]:
    """Return the settings of a record's first processed GIF, video or images."""
    rendered = [
        output
        for output in _processed_outputs(contents)
        if output.get("format") not in _BUNDLE_FORMATS
    ]
    return (rendered[0].get("export_settings") or {}) if rendered else {}


def rerun_commands(contents: dict[str, Any], workflow_path: str | Path) -> list[str]:
    """
    Return the ``playnano`` commands that re-make a record's processed exports.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a provenance record.
    workflow_path : str or pathlib.Path
        The file to give to ``--processing-file`` and ``--analysis-file``: the
        provenance file itself, or one written by :func:`write_workflow_file`.

    Returns
    -------
    list of str
        A ``playnano process`` command with the recorded input, channel and
        export settings, writing the record's processed exports to
        ``./reproduced`` (:data:`RERUN_OUTPUT_FOLDER`), so the files it re-makes
        are not written over; and, when analysis was run, a ``playnano
        analyze`` command for the processed HDF5 file it writes. Exports of raw
        data are left out: ``playnano process`` exports processed data. What a
        command cannot re-make exactly is listed by :func:`rerun_notes`.
    """
    input_path = (contents.get("input") or {}).get("path") or "<input file>"
    outputs = _processed_outputs(contents)
    workflow = workflow_from_provenance(contents)
    if outputs:
        output_name = _output_name(outputs[0])
    elif (contents.get("input") or {}).get("path"):
        output_name = Path(str(input_path)).stem
    else:
        output_name = "output"
    command = ["playnano", "process", str(input_path)]
    command += ["--channel", _recorded_channel(contents)]
    if (_section(contents, "acquisition") or {}).get("resampled_to_square_pixels"):
        command.append("--square-pixels")
    command += ["--processing-file", str(workflow_path)]

    formats = list(dict.fromkeys(output.get("format") for output in outputs))
    bundles = [
        export_format for export_format in formats if export_format in _BUNDLE_FORMATS
    ]
    if "analysis" in workflow and "h5" not in bundles:
        bundles.append("h5")
    if bundles:
        command += ["--export", ",".join(bundles)]
    if "gif" in formats:
        command.append("--make-gif")
    videos = [
        export_format for export_format in formats if export_format in _VIDEO_FORMATS
    ]
    if videos:
        command += ["--make-video", ",".join(videos)]
    if any(export_format in _SEQUENCE_FORMATS for export_format in formats):
        command.append("--make-sequence")
    settings = _rendered_settings(contents)
    if settings:
        for setting, option in _SETTING_OPTIONS:
            value = settings.get(setting)
            if value is None:
                continue
            if str(value).startswith("-"):
                # "--zmin -1e-05" reads -1e-05 as an option: join with "=".
                command.append(f"{option}={value}")
            else:
                command += [option, str(value)]
        # None means the scale bar was turned off; 0 hides it. The option
        # takes whole numbers (see rerun_notes).
        scale_bar_nm = settings.get("scale_bar_nm") or 0
        command += ["--scale-bar-nm", str(round(scale_bar_nm))]
        if settings.get("draw_timestamp"):
            command.append("--draw-ts")
    command += ["--output-folder", RERUN_OUTPUT_FOLDER, "--output-name", output_name]
    commands = [shlex.join(command)]
    if "analysis" in workflow:
        # The exporters add _filtered when the re-run makes processed layers:
        # any step but a mask or a mask clear does.
        processed = any(
            step.get("step_type") not in ("mask", "clear")
            for step in _rerun_steps(contents)
            if isinstance(step, dict) and not _is_custom(step)
        )
        suffix = "_filtered" if processed else ""
        processed_file = f"{RERUN_OUTPUT_FOLDER}/{output_name}{suffix}.h5"
        analyze_command = ["playnano", "analyze", processed_file]
        analyze_command += ["--analysis-file", str(workflow_path)]
        analyze_command += ["--output-folder", RERUN_OUTPUT_FOLDER]
        analyze_command += ["--output-name", f"{output_name}_analysis"]
        commands.append(shlex.join(analyze_command))
    return commands


def rerun_notes(contents: dict[str, Any]) -> list[str]:
    """
    Say what the commands from :func:`rerun_commands` cannot re-make exactly.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a provenance record.

    Returns
    -------
    list of str
        One sentence for each difference: exports of raw data, which are not
        re-made; no processed exports recorded (a processing log); no input
        path, or an input that was not hashed (missing when exported, or a
        folder with no AFM frame files); an input file that already holds
        processed or saved raw data; and export settings that ``playnano
        process`` has no option for (a z-range of None, JPEG images, a scale bar
        that is not a whole number, another annotation size, other settings for
        a second file).
        Empty if the commands re-make every export.
    """
    notes = []
    all_outputs = contents.get("outputs") or []
    outputs = _processed_outputs(contents)
    if len(outputs) < len(all_outputs):
        notes.append(
            "Exports of raw data are not re-made: playnano process exports "
            "processed data."
        )
    if not outputs:
        notes.append(
            "No processed exports are recorded, so the command exports nothing: "
            "add --export, --make-gif, --make-video or --make-sequence."
        )
    recorded_input = contents.get("input") or {}
    if not recorded_input.get("path"):
        notes.append(
            "The record has no input path: replace <input file> with the file."
        )
    elif recorded_input.get("note"):
        notes.append(
            f"The input was not hashed when exported ({recorded_input['note']}): "
            f"check that {recorded_input['path']} holds the data before running "
            "the command."
        )
    processing = _section(contents, "processing") or {}
    if processing.get("steps_in_input_file"):
        notes.append(
            "The input file already holds processed data (see 'already_applied'); "
            "those steps are not run again. To re-make the input file, use its own "
            "provenance file."
        )
    if processing.get("steps_not_applied"):
        notes.append(
            "The input file holds raw data saved from a processed stack; the steps "
            "used then are in details: processing: steps_not_applied."
        )
    settings = _rendered_settings(contents)
    if settings:
        for setting in ("zmin", "zmax"):
            if settings.get(setting, "auto") is None:
                notes.append(
                    f"{setting} was None (the data's own range); the command uses "
                    "'auto' (the 1st or 99th percentile), as playnano process has "
                    "no option for None."
                )
        if any(output.get("format") in ("jpg", "jpeg") for output in outputs):
            notes.append("The images were JPEG; --make-sequence writes PNG.")
        scale_bar_nm = settings.get("scale_bar_nm")
        if scale_bar_nm is not None and scale_bar_nm != round(scale_bar_nm):
            notes.append(
                f"The scale bar was {scale_bar_nm} nm; --scale-bar-nm takes whole "
                f"numbers, so the command uses {round(scale_bar_nm)}."
            )
        font_scale = settings.get("font_scale", DEFAULT_FONT_SCALE)
        if font_scale != DEFAULT_FONT_SCALE:
            notes.append(
                f"The annotation size (font_scale) was {font_scale}; playnano "
                f"process uses {DEFAULT_FONT_SCALE}."
            )
        rendered_settings = {
            json.dumps(
                {
                    key: value
                    for key, value in (output.get("export_settings") or {}).items()
                    if key != "format"
                },
                sort_keys=True,
                default=str,
            )
            for output in outputs
            if output.get("format") not in _BUNDLE_FORMATS
        }
        if len(rendered_settings) > 1:
            notes.append(
                "The GIF, video and image files had different settings; the "
                "command uses the first file's for all of them."
            )
    return notes


def write_workflow_file(contents: dict[str, Any], path: str | Path) -> Path:
    """
    Write a record's steps as a file for ``--processing-file`` and ``--analysis-file``.

    Parameters
    ----------
    contents : dict
        A provenance file's contents, or a provenance record.
    path : str or pathlib.Path
        The YAML file to write; its folder is made if needed.

    Returns
    -------
    pathlib.Path
        The file written. It holds ``filters`` and, when analysis was run,
        ``analysis`` (see :func:`workflow_from_provenance`).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Processing and analysis steps from a playNano provenance file.\n"
    custom_steps = custom_step_names(contents)
    if custom_steps:
        header += (
            "# Left out: custom steps, which cannot be re-run from a file: "
            f"{', '.join(custom_steps)}.\n"
        )
    path.write_text(header + _to_yaml(workflow_from_provenance(contents)), "utf-8")
    return path


def _read_existing(path: Path) -> dict[str, Any] | None:
    """
    Return an existing provenance file's contents, or None if unreadable.

    Parameters
    ----------
    path : pathlib.Path
        The provenance file.

    Returns
    -------
    dict or None
        Its contents, or None if it does not exist or cannot be read.
    """
    try:
        return read_provenance_file(path)
    except (OSError, ValueError):
        return None


def _without_timestamp(environment: dict[str, Any] | None) -> dict[str, Any]:
    """Return an environment record without its ``timestamp``, for comparing."""
    return {
        key: value for key, value in (environment or {}).items() if key != "timestamp"
    }


def _software_versions(environment: dict[str, Any] | None) -> dict[str, Any]:
    """
    Return the Python and package versions of an environment record, for comparing.

    ``timestamp`` and ``platform`` are left out: the platform includes the
    operating system's kernel release, which a routine system update changes
    without changing the software that processed the data.
    """
    return {
        key: value
        for key, value in (environment or {}).items()
        if key not in ("timestamp", "platform")
    }


def _same_record_key(
    document: dict[str, Any], details: dict[str, Any], output: dict[str, Any]
) -> str:
    """
    Return what must match for two exports to share a provenance file.

    Parameters
    ----------
    document : dict
        The top part of a provenance file (``schema_version``, ``input``).
    details : dict
        Its ``details``.
    output : dict
        One of its ``outputs``.

    Returns
    -------
    str
        The schema version, input, data exported (channel, pixel sizes, frames;
        not whether it was raw), acquisition, the processing and analysis
        steps without the time each ran, and the Python and package versions
        that processed and exported the data (``environment`` and
        ``export_environment``, without ``timestamp`` and ``platform``), as JSON
        text, so that NaN values compare equal. The file has one ``details``
        record, so exports made with other versions cannot share it; the
        platform is still recorded, but an operating system update does not
        stop exports sharing the file.
    """

    def steps_without_timestamps(section: dict[str, Any] | None) -> dict[str, Any]:
        """Return a processing or analysis record without the times steps ran."""
        section = dict(section or {})
        for list_name in ("steps", "earlier_steps", "steps_in_input_file"):
            if list_name in section:
                section[list_name] = [
                    _without_timestamp(step) if isinstance(step, dict) else step
                    for step in section[list_name] or []
                ]
        return section

    data = {
        key: value
        for key, value in (output.get("data") or {}).items()
        if key not in ("raw", "time_range_s")
    }
    key = {
        "schema_version": document.get("schema_version"),
        "input": document.get("input"),
        "data": data,
        "acquisition": details.get("acquisition"),
        "processing": steps_without_timestamps(details.get("processing")),
        "analysis": steps_without_timestamps(details.get("analysis")),
        "environment": _software_versions(details.get("environment")),
        # Left out of the file when it is the same as the environment.
        "export_environment": _software_versions(
            details.get("export_environment") or details.get("environment")
        ),
    }
    return json.dumps(key, sort_keys=True, default=str)


def _software(record: dict[str, Any]) -> dict[str, Any]:
    """
    Summarise the software that processed the data, for the top of the file.

    Parameters
    ----------
    record : dict
        A record from :func:`build_export_provenance`.

    Returns
    -------
    dict
        ``playnano`` and every other package that supplied a step, with their
        versions, then ``python``.
    """
    environment = record.get("environment") or {}
    packages = (record.get("processing") or {}).get("packages") or {}
    software: dict[str, Any] = {
        "playnano": packages.get("playnano") or environment.get("playnano_version")
    }
    software.update(
        {name: version for name, version in packages.items() if name != "playnano"}
    )
    python_version = environment.get("python_version")
    software["python"] = python_version.split()[0] if python_version else None
    return software


def _details(record: dict[str, Any]) -> dict[str, Any]:
    """
    Return the full record kept at the end of a provenance file.

    Parameters
    ----------
    record : dict
        A record from :func:`build_export_provenance`.

    Returns
    -------
    dict
        ``acquisition``, ``processing`` (every step record, ``packages`` and
        ``custom_steps``), ``analysis`` (its steps, when analysis was run; the
        results are in the exported data), ``environment``, and
        ``export_environment`` when it differs from ``environment``.
    """
    details: dict[str, Any] = {
        "acquisition": record.get("acquisition") or {},
        "processing": record.get("processing") or {},
    }
    analysis = record.get("analysis") or {}
    if analysis.get("steps"):
        details["analysis"] = {"steps": analysis["steps"]}
    details["environment"] = record.get("environment")
    if _without_timestamp(record.get("export_environment")) != _without_timestamp(
        record.get("environment")
    ):
        details["export_environment"] = record.get("export_environment")
    return details


def _sidecar_document(
    record: dict[str, Any], outputs: list[dict[str, Any]], details: dict[str, Any]
) -> dict[str, Any]:
    """
    Arrange a provenance record for people to read, top to bottom.

    Parameters
    ----------
    record : dict
        A record from :func:`build_export_provenance`.
    outputs : list of dict
        The exported files (see :func:`_describe_output`).
    details : dict
        The full record (see :func:`_details`).

    Returns
    -------
    dict
        ``schema_version``, ``written_at``, ``input``, ``channel``,
        ``square_pixels`` (only if frames were resampled), ``already_applied``
        (only for an input file that holds processed data), ``filters``,
        ``custom_steps_not_rerun`` (only if there are any), ``analysis`` (only
        when analysis was run), ``outputs``, ``software`` and ``details``.
    """
    document: dict[str, Any] = {
        "schema_version": record["schema_version"],
        "written_at": record["written_at"],
        "input": record["input"],
        "channel": (outputs[-1].get("data") or {}).get("channel"),
    }
    if (record.get("acquisition") or {}).get("resampled_to_square_pixels"):
        document["square_pixels"] = True
    applied = (record.get("processing") or {}).get("steps_in_input_file")
    if applied:
        document["already_applied"] = [_step_entry(step) for step in applied]
    workflow = workflow_from_provenance(record)
    document["filters"] = workflow["filters"]
    custom_steps = custom_step_names(record)
    if custom_steps:
        document["custom_steps_not_rerun"] = custom_steps
    if "analysis" in workflow:
        document["analysis"] = workflow["analysis"]
    document["outputs"] = outputs
    document["software"] = _software(record)
    document["details"] = details
    return document


def _header(document: dict[str, Any], path: Path) -> str:
    """
    Return the comment at the top of a provenance file: what it is, how to re-run.

    Parameters
    ----------
    document : dict
        The file's contents (see :func:`_sidecar_document`).
    path : pathlib.Path
        The provenance file.

    Returns
    -------
    str
        Comment lines, each starting with ``#``.
    """
    files = ", ".join(output["file"] for output in document["outputs"])
    lines = [
        f"# playNano provenance for {files}.",
        "# What went in, what was done to it and what came out.",
        "# 'filters' and 'analysis' can be given to --processing-file and",
        "# --analysis-file. To re-make the processed files in a folder",
        f"# '{RERUN_OUTPUT_FOLDER}', run from this folder:",
    ]
    lines += [f"#   {command}" for command in rerun_commands(document, path.name)]
    if document.get("custom_steps_not_rerun"):
        lines.append(
            "# Custom steps (added in Python with fn=) are not in 'filters' and are "
            "not re-run."
        )
    lines += [f"# Note: {note}" for note in rerun_notes(document)]
    return "\n".join(lines) + "\n\n"


def write_provenance_sidecar(
    output_path: str | Path,
    stack,
    export_settings: dict[str, Any],
    output_files: list[str] | None = None,
) -> Path:
    """
    Write or update the provenance file for an exported file.

    Parameters
    ----------
    output_path : str or pathlib.Path
        The exported file, or the folder of an image sequence. It must already
        exist: its SHA-256 hash is recorded.
    stack : AFMImageStack
        The exported stack.
    export_settings : dict
        How it was exported: ``format``, and as they apply ``cmap``, ``zmin``,
        ``zmax``, ``fps``, ``scale_bar_nm``, ``draw_timestamp`` and ``raw``.
    output_files : list of str, optional
        For an image sequence, the names of the images this export wrote, so
        that images left in the folder from an earlier export are not listed.
        If None, every file in the folder is listed.

    Returns
    -------
    pathlib.Path
        The provenance file (see :func:`sidecar_path`).

    Notes
    -----
    The file is YAML, laid out to be read from the top: comments on how to
    re-run it, then ``input``, ``channel``, ``filters``, ``analysis``,
    ``outputs`` and ``software``, and the full record under ``details``. If it
    exists and describes the same input, processing and analysis, this export
    is added to its ``outputs`` (replacing an entry for the same file name).
    Otherwise, also when other software versions processed or exported the
    data, the file is replaced, with a warning.
    """
    output_path = Path(output_path)
    path = sidecar_path(output_path)
    record = build_export_provenance(stack, export_settings)
    output_entry = _describe_output(
        output_path, record["export_settings"] or {}, output_files
    )
    # What was exported (raw or processed frames) can differ between outputs.
    output_entry["data"] = record.pop("data")
    output_entry["written_at"] = record["written_at"]
    details = _details(record)

    existing = _read_existing(path)
    outputs: list[dict[str, Any]] = []
    if existing is not None:
        new_key = _same_record_key(record, details, output_entry)
        same_data = all(
            _same_record_key(existing, existing.get("details") or {}, entry) == new_key
            for entry in existing.get("outputs") or [{}]
        )
        if same_data:
            outputs = [
                entry
                for entry in existing.get("outputs", [])
                if entry.get("file") != output_entry["file"]
            ]
        else:
            logger.warning(
                "Replacing the provenance file %s: it described another input, "
                "channel, frames, processing, analysis or software versions "
                "than %s.",
                path,
                output_path.name,
            )
    outputs.append(output_entry)
    document = _sidecar_document(record, outputs, details)
    summary = {key: value for key, value in document.items() if key != "details"}
    details_comment = (
        "\n# The full record, for software: every step's version and source, "
        "and the environment.\n"
    )
    text = (
        _header(document, path)
        + _to_yaml(summary)
        + details_comment
        + _to_yaml({"details": details})
    )
    path.write_text(text, encoding="utf-8")
    logger.info("Provenance written to %s", path)
    return path


def write_provenance_sidecar_safely(
    output_path: str | Path,
    stack,
    export_settings: dict[str, Any],
    output_files: list[str] | None = None,
) -> Path | None:
    """
    Write the provenance file for an export, logging a warning if that fails.

    The exporters use this, so a problem with the provenance file does not
    stop the export or the exports after it. Arguments are as for
    :func:`write_provenance_sidecar`.

    Parameters
    ----------
    output_path : str or pathlib.Path
        The exported file, or the folder of an image sequence.
    stack : AFMImageStack
        The exported stack.
    export_settings : dict
        How it was exported.
    output_files : list of str, optional
        For an image sequence, the names of the images this export wrote.

    Returns
    -------
    pathlib.Path or None
        The provenance file, or None if it could not be written.
    """
    try:
        return write_provenance_sidecar(
            output_path, stack, export_settings, output_files
        )
    except Exception as error:  # noqa: BLE001 - the export itself succeeded
        logger.warning(
            "Could not write the provenance file for %s: %s", output_path, error
        )
        return None
