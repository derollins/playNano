"""Record the software environment for provenance."""

import importlib.metadata
import platform
import sys

from playnano.utils.time_utils import utc_now_iso

KEY_DEPENDENCIES = [
    "numpy",
    "h5py",
    "scipy",
    "scikit-learn",
    "scikit-image",
    "pandas",
    "Pillow",
    "matplotlib",
    "afmreader",
]


def gather_environment_info() -> dict:
    """
    Describe the software environment, for provenance records.

    Returns
    -------
    dict
        ``"timestamp"`` (UTC, ISO 8601), ``"python_version"``, ``"platform"``
        (system, release and machine), ``"playnano_version"``
        (``playnano.__version__``) and ``"<package>_version"`` for each package in
        ``KEY_DEPENDENCIES`` that is installed.
    """
    info = {
        "timestamp": utc_now_iso(),
        "python_version": sys.version.replace("\n", " "),
        "platform": f"{platform.system()}-{platform.release()}-{platform.machine()}",
    }
    # The same version the step records use (``playnano.__version__``): the
    # installed metadata can be out of date in a development install.
    from playnano import __version__ as playnano_version

    info["playnano_version"] = playnano_version

    for pkg in KEY_DEPENDENCIES:
        try:
            info[f"{pkg}_version"] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return info
