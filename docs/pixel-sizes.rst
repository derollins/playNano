.. _pixel-sizes:

Pixel sizes
===========

playNano uses one pixel size per frame, ``frame_pixel_size_nm`` (the size along
the fast-scan X axis), for both axes. Two cases need care, and playNano warns
about both when a file is loaded:

- **Non-square pixels**: the X and Y pixel sizes differ.
- **The pixel size changes during a recording**: frames have different pixel
  sizes.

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

Pixel size changing during a recording
--------------------------------------

A recording can change scan size partway through, so frames have different
pixel sizes. Each frame's own size is in its ``frame_pixel_size_nm``; the
stack's ``pixel_size_nm`` is the first frame's, and scale bars in the viewer and
exports use each frame's own size.

Processing and analysis work in pixels, though, so frames at different pixel
sizes cannot be aligned or tracked together. A warning names the runs of frames
with one pixel size; before aligning frames or tracking particles, keep only
frames with one pixel size. The warning gives the step that keeps the longest
run, ready to paste into ``--processing``. For example, for a recording whose
frames 34-386 share one pixel size:

.. code-block:: bash

   playnano process zoom.aris --processing "select_frame_range:start=34,end=387; align_frames"

or in a processing file:

.. code-block:: yaml

   filters:
     - name: select_frame_range
       start: 34
       end: 387
     - name: align_frames

The step is recorded in the stack's provenance, and a later run starts again
from all the raw frames. In Python, ``stack[34:387]`` also keeps those frames and
records the same step in the new stack's provenance, but the new stack has no
raw data to start again from. Either way, the stack's ``pixel_size_nm`` becomes
its new first frame's.

Saving
------

NPZ and HDF5 bundles keep each frame's X and Y sizes. OME-TIFF files hold one
size for each axis, written as ``PhysicalSizeX`` and ``PhysicalSizeY``, so all
frames must share them (see :doc:`exporting`). A non-square stack saved without
resampling warns again when it is loaded.

Viewers such as Fiji show one image pixel per screen pixel, so a non-square
image looks squashed there too, but its measurements use both sizes.
