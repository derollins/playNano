.. _incomplete-frames:

Incomplete frames
=================

If a recording is stopped partway through a frame, that frame is only partly
scanned. JPK files mark the lines not scanned, and other pixels without valid
data, with a "no data" value, which loads as a height that was never measured
(a deep spike).

What playNano records
---------------------

playNano loads ``.jpk`` folders and ``.h5-jpk`` files unchanged and records, in
each frame's metadata, the number of whole lines with no data
(``unscanned_lines``), of all such pixels (``no_data_pixels``) and the value
they loaded as (``no_data_value``). One warning names frames with unscanned
lines and frames where more than 1% of the pixels have no data (often the tip
losing the surface), and counts frames with a few isolated pixels (common near
the start of a frame).

Setting them to NaN
-------------------

Add the ``no_data_to_nan`` filter as the first processing step to set these
pixels to NaN; it is recorded in the provenance like any step, and the raw data
keep the values from the file. Processing then skips the NaN pixels (levelling,
zero-mean and the Gaussian filter use only finite pixels), and the
``replace_nan`` step fills them if needed.

The step needs the ``no_data_value`` the reader recorded. NPZ and HDF5 bundles
keep it, but OME-TIFF files do not: run ``no_data_to_nan`` on the original file
or on a bundle, or before exporting to OME-TIFF. On a stack reloaded from
OME-TIFF the step changes nothing and logs a warning.

Leave incomplete frames out before aligning or cropping (``intersection_crop``
and ``crop_square`` treat the missing lines like alignment padding and crop them
from every frame), with the ``drop_frames`` or ``drop_final_frames`` processing
step. Slicing the stack also works, and records the slice as a
``select_frame_range`` step.

.. code-block:: python

   pipeline = ProcessingPipeline(stack)
   pipeline.add_filter("drop_final_frames")
   pipeline.add_filter("no_data_to_nan")
   pipeline.add_filter("remove_plane")
   pipeline.run()

or on the command line:

.. code-block:: bash

   playnano process recording.h5-jpk --processing "drop_final_frames; no_data_to_nan; remove_plane"
