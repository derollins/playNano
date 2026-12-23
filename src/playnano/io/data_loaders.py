"""
Load stacks saved by playNano as NPZ, HDF5 or OME-TIFF files.

- :func:`load_npz_bundle` and :func:`load_h5_bundle` restore everything
  :mod:`playnano.io.export_data` saved: data, processed layers, masks, frame
  metadata, provenance and the saved metadata from before frame removal.
- :func:`load_ome_tiff_stack` restores the data, pixel size, frame times,
  channel name and provenance. OME-TIFF files do not hold processed layers or
  masks.

Usually these are called through :func:`playnano.io.loader.load_afm_stack` or
:meth:`playnano.afm_stack.AFMImageStack.load_data`, which choose the loader from
the file extension.
"""

import json
import logging
import pickle
from pathlib import Path

import h5py
import numpy as np
import tifffile

from playnano.afm_stack import AFMImageStack

logger = logging.getLogger(__name__)


def _attach_saved_provenance(
    stack: AFMImageStack, saved: dict, path, bundle_type: str
) -> None:
    """
    Merge provenance read from a file over the stack's default structure.

    Top-level sections the file does not have keep their defaults (for
    example ``processing`` with an empty ``steps`` list), so a file with
    partial or no provenance, such as a plain TIFF, can still be processed.
    Sections that are dicts in both are merged, the file's keys winning.
    ``provenance["bundle"]`` records the file and its type.

    Parameters
    ----------
    stack : AFMImageStack
        The newly built stack; its ``provenance`` is updated in place.
    saved : dict
        Provenance read from the file (may be empty).
    path : str or pathlib.Path
        The file, recorded as ``bundle_file``.
    bundle_type : str
        ``"npz"``, ``"h5"`` or ``"ome-tiff"``.
    """
    saved = dict(saved)
    saved_data = saved.pop("saved_data", None)
    merged = stack.provenance
    for key, value in saved.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = {**merged[key], **value}
        else:
            merged[key] = value
    merged.setdefault("bundle", {}).update(
        bundle_file=str(path), bundle_type=bundle_type
    )
    _set_aside_steps_not_to_rerun(stack, saved_data)


def _set_aside_steps_not_to_rerun(stack: AFMImageStack, saved_data: str | None) -> None:
    """
    Move saved processing steps that must not run again out of ``steps``.

    ``earlier_steps`` (steps from before a slice or an earlier run) are always
    already in the file's data, raw layer included, so they move to
    ``processing["steps_in_input_file"]``. For ``steps``:

    - a pipeline run on a loaded stack starts from ``stack.processed["raw"]``
      when the file has it (NPZ and HDF5 files of processed data), so the
      steps can run again from it and stay in ``steps``;
    - if the file holds processed data without the raw layer (OME-TIFF files,
      or a slice saved as a file), the steps are already in the data and move
      to ``steps_in_input_file`` too;
    - if the file holds raw data (an export with ``raw=True``), the steps were
      never applied to it and move to ``processing["steps_not_applied"]``.

    Parameters
    ----------
    stack : AFMImageStack
        The loaded stack; its provenance is changed in place.
    saved_data : str or None
        ``"raw"`` or ``"processed"`` as recorded when the file was saved; None
        for files saved before this was recorded, taken as processed.
    """
    processing = stack.provenance.get("processing")
    if not processing:
        return
    in_input_file = list(processing.pop("earlier_steps", None) or [])
    steps = list(processing.get("steps") or [])
    if steps and not (saved_data != "raw" and "raw" in stack.processed):
        if saved_data == "raw":
            processing["steps_not_applied"] = (
                list(processing.get("steps_not_applied") or []) + steps
            )
        else:
            in_input_file += steps
        processing["steps"] = []
        processing["keys_by_name"] = {}
    if in_input_file:
        processing["steps_in_input_file"] = (
            list(processing.get("steps_in_input_file") or []) + in_input_file
        )


#: The only pickle globals an object array of text needs: NumPy's array
#: constructor (``numpy.core`` in NumPy 1, ``numpy._core`` in NumPy 2), the
#: array class and the dtype class.
_SAFE_NUMPY_GLOBALS = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
}


class _TextArrayUnpickler(pickle.Unpickler):
    """Unpickler that can rebuild NumPy arrays of text and nothing else."""

    def find_class(self, module: str, name: str):
        if (module, name) not in _SAFE_NUMPY_GLOBALS:
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        if name == "ndarray":
            return np.ndarray
        if name == "dtype":
            return np.dtype
        try:
            from numpy._core.multiarray import _reconstruct
        except ImportError:  # NumPy 1
            from numpy.core.multiarray import _reconstruct
        return _reconstruct


def _read_legacy_text_array(npz, key: str, path) -> np.ndarray:
    """
    Read an object array written by playNano before 0.5.4, without running code.

    ``save_npz_bundle`` used to store the channel name and JSON text as object
    arrays, which NumPy pickles. They are unpickled here with
    :class:`_TextArrayUnpickler`, which can only rebuild NumPy arrays, and the
    result must hold only ``str`` or ``bytes``.

    Raises
    ------
    ValueError
        If the array holds anything other than text, or cannot be read.
    """
    member = f"{key}.npy"
    try:
        with npz.zip.open(member) as fp:
            version = np.lib.format.read_magic(fp)
            if version == (1, 0):
                np.lib.format.read_array_header_1_0(fp)
            elif version == (2, 0):
                np.lib.format.read_array_header_2_0(fp)
            else:
                raise ValueError(f"unsupported .npy version {version}")
            arr = _TextArrayUnpickler(fp).load()
    except (pickle.UnpicklingError, ValueError, EOFError, AttributeError) as e:
        raise ValueError(
            f"{path}: array '{key}' is not plain text and was not loaded, "
            f"because it could run code ({e}). Only open .npz files you trust."
        ) from None
    if not isinstance(arr, np.ndarray) or not all(
        isinstance(v, (str, bytes)) for v in arr.flat
    ):
        raise ValueError(f"{path}: array '{key}' is not plain text and was not loaded.")
    logger.debug("Read '%s' saved by playNano before 0.5.4.", key)
    return arr


def _read_npz_without_pickle(path) -> dict[str, np.ndarray]:
    """
    Read every array of an ``.npz`` file without running pickled code.

    Plain arrays are read with ``allow_pickle=False``; object arrays go
    through :func:`_read_legacy_text_array`.
    """
    arrays = {}
    with np.load(str(path), allow_pickle=False) as npz:
        for key in npz.files:
            try:
                arrays[key] = npz[key]
            except ValueError as e:
                if "allow_pickle" not in str(e):
                    raise
                arrays[key] = _read_legacy_text_array(npz, key, path)
    return arrays


def load_npz_bundle(path: Path, channel: str = "height_trace") -> AFMImageStack:
    """
    Load a stack from an NPZ bundle.

    Reads files written by :func:`~playnano.io.export_data.save_npz_bundle`.
    The file is read without running any code it contains: bundles from
    playNano 0.5.4 and later hold only plain arrays, and the text fields of
    older bundles (stored as pickled object arrays) are read with a restricted
    unpickler that only rebuilds arrays of text.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``.npz`` file.
    channel : str, optional
        Ignored; the channel saved in the bundle is used. Accepted so all
        loaders can be called the same way by
        :func:`~playnano.io.loader.load_afm_stack`.

    Returns
    -------
    AFMImageStack
        The stack, with ``processed``, ``masks``, ``frame_metadata``,
        ``state_backups`` and ``provenance`` restored.
        ``stack.provenance["bundle"]`` records the file it was read from
        (``bundle_file``) and its type (``bundle_type``).

    Raises
    ------
    KeyError
        If ``data``, ``pixel_size_nm`` or ``channel`` is missing.
    ValueError
        If ``frame_metadata_json`` or ``provenance_json`` is missing, a JSON
        entry cannot be decoded, or the file contains pickled objects other
        than text (which could run code).
    """
    arrs = _read_npz_without_pickle(path)

    # Core data
    data = arrs["data"]
    pixel_size_nm = float(arrs["pixel_size_nm"].item())
    channel = str(arrs["channel"].item())

    # Metadata
    try:
        frame_metadata = json.loads(arrs["frame_metadata_json"].item())
    except KeyError:
        raise ValueError(f"{path} missing 'frame_metadata_json'") from None
    except Exception as e:
        raise ValueError(
            f"{path}: invalid JSON in 'frame_metadata_json': {e}"
        ) from None

    try:
        provenance = json.loads(arrs["provenance_json"].item())
    except KeyError:
        raise ValueError(f"{path} missing 'provenance_json'") from None
    except Exception as e:
        raise ValueError(f"{path}: invalid JSON in 'provenance_json': {e}") from None

    state_backups = None
    if "state_backups_json" in arrs:
        try:
            state_backups = json.loads(arrs["state_backups_json"].item())
        except Exception as e:
            raise ValueError(
                f"{path}: invalid JSON in 'state_backups_json': {e}"
            ) from None

    # Build stack
    stack = AFMImageStack(
        data=data,
        pixel_size_nm=pixel_size_nm,
        channel=channel,
        file_path=path,
        frame_metadata=frame_metadata,
    )
    if state_backups is not None:
        stack.state_backups = state_backups

    # Processed and mask layers
    for key in arrs:
        if key.startswith("processed__"):
            step = key.split("__", 1)[1]
            stack.processed[step] = arrs[key].astype(np.float32)
        elif key.startswith("masks__"):
            mask = key.split("__", 1)[1]
            stack.masks[mask] = arrs[key].astype(bool)

    # After the layers: whether the file has raw data decides where steps go.
    _attach_saved_provenance(stack, provenance, path, "npz")

    return stack


def load_h5_bundle(path: Path, channel: str = "height_trace") -> AFMImageStack:
    """
    Load a stack from an HDF5 bundle.

    Reads files written by :func:`~playnano.io.export_data.save_h5_bundle`.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``.h5`` file.
    channel : str, optional
        Ignored; the channel saved in the bundle is used. Accepted so all
        loaders can be called the same way by
        :func:`~playnano.io.loader.load_afm_stack`.

    Returns
    -------
    AFMImageStack
        The stack, with ``processed``, ``masks``, ``frame_metadata``,
        ``state_backups`` (if saved) and ``provenance`` restored.
        ``stack.provenance["bundle"]`` records the file it was read from
        (``bundle_file``) and its type (``bundle_type``).

    Raises
    ------
    KeyError
        If the ``/data`` dataset or the ``pixel_size_nm`` or ``channel``
        attribute is missing.
    ValueError
        If ``/frame_metadata_json`` or ``/provenance_json`` is missing, or a
        JSON dataset cannot be decoded.
    """
    with h5py.File(str(path), "r") as f:
        data = f["data"][()].astype(np.float32)
        pixel_size_nm = float(f.attrs["pixel_size_nm"])
        channel = str(f.attrs["channel"])

        processed = {
            n: ds[()].astype(np.float32) for n, ds in f.get("processed", {}).items()
        }
        masks = {n: ds[()].astype(bool) for n, ds in f.get("masks", {}).items()}

        if "frame_metadata_json" not in f:
            raise ValueError(f"{path} missing 'frame_metadata_json'")
        if "provenance_json" not in f:
            raise ValueError(f"{path} missing 'provenance_json'")

        try:
            frame_metadata = json.loads(f["frame_metadata_json"][()].decode("utf-8"))
            provenance = json.loads(f["provenance_json"][()].decode("utf-8"))
        except Exception as e:
            raise ValueError(f"{path}: invalid JSON metadata: {e}") from None

        state_backups = None
        if "state_backups_json" in f:
            try:
                state_backups = json.loads(f["state_backups_json"][()].decode("utf-8"))
            except Exception as e:
                raise ValueError(f"{path}: invalid 'state_backups_json': {e}") from None

        stack = AFMImageStack(
            data=data,
            pixel_size_nm=pixel_size_nm,
            channel=channel,
            file_path=path,
            frame_metadata=frame_metadata,
        )

        stack.processed = processed
        stack.masks = masks
        if state_backups is not None:
            stack.state_backups = state_backups

        _attach_saved_provenance(stack, provenance, path, "h5")

    return stack


def _read_ome_xml(
    ome_xml: str | None, path, n_frames: int, channel: str
) -> tuple[float, float | None, list[float], str]:
    """
    Read the pixel sizes, frame times and channel name from OME-XML.

    Parameters
    ----------
    ome_xml : str or None
        The file's OME-XML, or None for a plain TIFF.
    path : str or pathlib.Path
        The file, for warnings.
    n_frames : int
        Number of frames, for the default times.
    channel : str
        Channel name to use if the XML does not give one.

    Returns
    -------
    tuple of (float, float or None, list of float, str)
        X pixel size in nm (1.0 if missing, with a warning), Y pixel size in nm
        (None if missing), frame times in s (the frame index if missing) and
        the channel name.
    """
    import xml.etree.ElementTree as ET

    ps_nm = 1.0
    pixel_size_y_nm = None
    timestamps = [float(i) for i in range(n_frames)]
    if ome_xml is None:
        logger.warning(
            "%s is not an OME-TIFF: pixel size assumed to be 1.0 nm and frame "
            "times set to the frame index.",
            path,
        )
        return ps_nm, pixel_size_y_nm, timestamps, channel
    try:
        root = ET.fromstring(ome_xml)
        ns = {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}

        pixels = root.find(".//ome:Pixels", namespaces=ns)
        if pixels is not None and pixels.attrib.get("PhysicalSizeX"):
            ps_nm = float(pixels.attrib["PhysicalSizeX"]) * 1e3  # µm → nm
        else:
            logger.warning(
                "%s has no PhysicalSizeX: pixel size assumed to be 1.0 nm.", path
            )
        if pixels is not None and pixels.attrib.get("PhysicalSizeY"):
            pixel_size_y_nm = float(pixels.attrib["PhysicalSizeY"]) * 1e3

        planes = root.findall(".//ome:Plane", namespaces=ns)
        time_points = [float(p.attrib.get("DeltaT", i)) for i, p in enumerate(planes)]
        if time_points:
            timestamps = time_points

        channel_elem = root.find(".//ome:Channel", namespaces=ns)
        if channel_elem is not None and "Name" in channel_elem.attrib:
            channel = channel_elem.attrib["Name"]
    except Exception as e:
        logger.warning(f"Failed to parse OME-XML metadata for {path}: {e}")
    return ps_nm, pixel_size_y_nm, timestamps, channel


def load_ome_tiff_stack(path: Path, channel: str = "height_trace") -> AFMImageStack:
    """
    Load a stack from an OME-TIFF file.

    Made for files saved by :func:`~playnano.io.export_data.save_ome_tiff_stack`,
    but other OME-TIFF stacks with axes (T, C, Z, Y, X) or (T, Y, X) also load;
    only the first channel and Z plane are read.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``.ome.tif`` file.
    channel : str, optional
        Channel name to use if the file does not name one. Default is
        ``"height_trace"``.

    Returns
    -------
    AFMImageStack
        The stack, as float32. Values are taken from the OME metadata where
        present, with these fallbacks:

        - pixel size from ``PhysicalSizeX`` (µm, converted to nm), else 1.0 nm;
        - Y pixel size (``frame_pixel_size_y_nm``) from ``PhysicalSizeY``, else
          unknown (None), so non-square pixels are found again on loading;
        - frame times from each plane's ``DeltaT``, else the frame index;
        - provenance from TIFF tag 65000, else from a ``UserDataProvenance``
          entry in the image description, else empty.

        ``frame_metadata`` holds only ``timestamp``, ``frame_pixel_size_nm`` and
        ``frame_pixel_size_y_nm``.
        ``stack.provenance["bundle"]`` records the file it was read from
        (``bundle_file``) and its type (``bundle_type``).

    Raises
    ------
    ValueError
        If the image does not have 3 or 5 dimensions.
    """
    # read image + ome metadata
    with tifffile.TiffFile(path) as tif:
        img = tif.asarray()
        ome_xml = tif.ome_metadata
        description_tag = tif.pages[0].tags.get("ImageDescription")
        metadata_dict = {}
        if description_tag is not None:
            try:
                metadata_dict = json.loads(description_tag.value)
            except Exception:
                metadata_dict = {}

        # Try to read the custom tag (example tag 65000)
        custom_tag_id = 65000
        custom_tag_data = None
        if custom_tag_id in tif.pages[0].tags:
            try:
                custom_tag_data = json.loads(
                    tif.pages[0].tags[custom_tag_id].value.decode("utf-8")
                )
            except Exception as e:
                logger.warning(f"Could not decode custom tag {custom_tag_id}: {e}")

        # Normalize dimensions. tifffile drops length-1 axes, so a one-frame
        # file reads as 2D (Y, X).
        if img.ndim == 5:
            data = img[:, 0, 0, :, :].astype(np.float32)
        elif img.ndim == 3:
            data = img.astype(np.float32)
        elif img.ndim == 2:
            data = img[np.newaxis].astype(np.float32)
        else:
            raise ValueError(f"Unexpected OME-TIFF shape: {img.shape}")

        ps_nm, pixel_size_y_nm, timestamps, channel_name = _read_ome_xml(
            ome_xml, path, data.shape[0], channel
        )

        frame_metadata = [{"timestamp": t} for t in timestamps]
        for frame in frame_metadata:
            frame["frame_pixel_size_nm"] = ps_nm
            frame["frame_pixel_size_y_nm"] = pixel_size_y_nm

        stack = AFMImageStack(
            data=data,
            pixel_size_nm=ps_nm,
            channel=channel_name,
            file_path=path,
            frame_metadata=frame_metadata,
        )

        provenance_clean = {}
        if custom_tag_data is not None:
            provenance_clean = custom_tag_data
        elif "UserDataProvenance" in metadata_dict:
            try:
                provenance_clean = json.loads(metadata_dict["UserDataProvenance"])
            except Exception as e:
                logger.warning(f"Could not decode provenance from {path}: {e}")

        _attach_saved_provenance(stack, provenance_clean, path, "ome-tiff")

        return stack
