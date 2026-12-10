"""
Deprecated: use :mod:`playnano.utils.decorators` instead.

This module was renamed to :mod:`playnano.utils.decorators`, which also holds
the decorators for filters that read frame metadata. Importing it still works,
with a :class:`DeprecationWarning`, and will stop working in a future release.
"""

import warnings

from playnano.utils.decorators import versioned_filter  # noqa: F401

warnings.warn(
    "playnano.utils.versioning is deprecated and will be removed in a future "
    "release; import versioned_filter from playnano.utils.decorators instead.",
    DeprecationWarning,
    stacklevel=2,
)
