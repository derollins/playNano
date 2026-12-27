"""Constants and default configurations for the playNano application."""

# Steps the GUI runs on "Apply Filters" (F) when it was given no processing steps.
# The mask keeps features out of the background fits. It is cleared before the
# last step: with it on, zeroing averages only the lower part of the noise, and
# the background ends up to half a noise standard deviation above zero.
default_steps_with_kwargs = [
    ("remove_plane", {}),
    ("polynomial_flatten", {"order": 2}),
    ("mask_mean_offset", {"factor": 0.5}),
    ("row_median_align", {}),
    ("polynomial_flatten", {"order": 2}),
    ("clear", {}),
    ("zero_median", {}),
]

# Number of bins for Z‑value histogram in the GUI
HIST_BINS = 100
