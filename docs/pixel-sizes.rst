.. _pixel-sizes:

Pixel sizes
===========

playNano uses one pixel size per frame, ``frame_pixel_size_nm`` (the size along
the fast-scan X axis), for both axes, so it warns when a file is loaded if
the X and Y pixel sizes differ (non-square pixels).

Each frame's Y size is kept in its ``frame_pixel_size_y_nm`` (see "Loading and
Metadata" in :doc:`introduction`).

Non-square pixels
-----------------

An image can be recorded with different pixel sizes in X and Y, for example a
1 µm x 1 µm area scanned with 512 samples per line and 256 lines (1.95 nm x
3.91 nm pixels). Such an image would be shown squashed to half its height, and
lengths, areas and volumes along Y would be wrong. When the two sizes differ by
more than 1%, a warning names both.

To resample the frames to square pixels, load with ``square_pixels=True``:

.. code-block:: python

   from playnano.afm_stack import AFMImageStack

   stack = AFMImageStack.load_data("scan_folder", channel="Height", square_pixels=True)

or use ``--square-pixels`` with ``play``, ``process``, ``analyze`` or ``wizard``:

.. code-block:: bash

   playnano process scan_folder --channel Height --square-pixels --processing "remove_plane"

Files whose pixels are already square are not changed. A non-square area with
square pixels (for example 256 x 128 pixels over 500 nm x 250 nm) needs nothing.

How resampling works
^^^^^^^^^^^^^^^^^^^^

The axis with the larger pixel size is resampled to the smaller size, so no
measured lines are dropped. In the example above, the 256 lines become 512 and
the pixels become 1.95 nm x 1.95 nm. The new values are found by linear
interpolation between pixel centres: each is a weighted average of the two
nearest measured values along that axis, so it never lies outside their range.
Almost every value along the resampled axis is interpolated, not measured, so
resampling adds no detail.

``stack.acquisition["resampled_to_square_pixels"]`` records the original shape,
the method and, for each run of frames with one pixel size, the original and new
pixel sizes. It is saved with the stack's provenance.

Resampling happens when the file is loaded, before any processing; a stack that
already has processed data cannot be resampled.

Where the sizes come from
^^^^^^^^^^^^^^^^^^^^^^^^^

The pixel sizes are the nominal ones in the file (scan size divided by the
number of pixels). Resampling makes them equal; it does not correct errors in
the scanner's calibration.

For NanoScope ``.spm`` files the Y size is ``Slow Axis Size`` divided by the
lines set, or else the stored image's slow length (``Scan Size`` divided by its
``Aspect Ratio``, written as ``M:N`` or as log2 of the ratio) divided by its
number of lines, so images captured with "Capture Now" are sized correctly.
Other software that uses only the X pixel size (for example AFMReader and
TopoStats) reports a different Y size for files whose pixels are not square.

Saving
------

NPZ and HDF5 bundles keep each frame's X and Y sizes, so a non-square stack
saved without resampling warns again when it is loaded.
