"""Error classes for playNano."""


class LoadError(Exception):
    """Raised when loading AFM data fails."""

    pass


class ProcessingError(Exception):
    """
    Raised when a processing step fails while a pipeline runs.

    The message names the step, and the frame for steps applied frame by frame.
    The original error is kept as ``__cause__``.
    """

    pass


class StepParameterError(TypeError):
    """
    Raised when a processing step is added with parameters it does not accept.

    Also raised when a required parameter is missing. A subclass of
    :class:`TypeError`, which is what calling the step's function with the
    wrong arguments would raise.
    """

    pass
