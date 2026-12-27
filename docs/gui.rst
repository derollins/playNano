GUI: Interactive Playback
=========================

The ``playnano play`` subcommand launches the **interactive playNano GUI** -
a PySide6 application for browsing, filtering, visualising, and exporting
AFM stacks. It is installed with the ``gui`` extra:
``python -m pip install "playnano[gui]"`` (see :doc:`installation`).

Overview
--------

The GUI provides:

- **Playback controls** - play / pause, FPS control, and frame slider.
- **Filter application** - run a pre-configured processing pipeline on demand and
  update the processed view.
- **Raw vs processed views** - toggle between original frames and a flattened (processed)
  version produced by the Processing pipeline.
- **Annotations** - timestamp and scale-bar overlays (configurable length).
- **Interactive Z-scale histogram** - draggable zmin / zmax lines, "Auto" reset,
  and numeric spin boxes for precise control.
- **Colormap selection** - choose from new, optimised, playNano colourmaps or built-in Matplotlib
  colormaps for the viewer and exports.
- **Export panel** - save animated and annotated videos, GIFs and image sequences or processed data
  bundles (NPZ, OME-TIFF, HDF5).

.. image:: images/GUI_window.png
   :alt: playNano GUI main window
   :align: center
   :width: 400px

Command-line access
-------------------

The GUI is launched via the ``playnano play`` command:

.. code-block:: bash

   playnano play /path/to/afm_file.h5-jpk \
       [--channel CHANNEL] \
       [--square-pixels] \
       [--processing PROCESSING_STEPS_STR | --processing-file PIPELINE_FILE] \
       [--output-folder OUTPUT_DIR] \
       [--output-name BASE_NAME] \
       [--scale-bar-nm SCALE_BAR_INT] \
       [--zmin MIN_Z] \
       [--zmax MAX_Z] \
       [--cmap COLORMAP_NAME] \
       [--fps FRAMES_PER_SECOND]

Arguments & common options
^^^^^^^^^^^^^^^^^^^^^^^^^^

- **input_file** (*str*, required)
  Path to an AFM file (e.g. ``.h5-jpk``) or a folder of frame files.

- **--channel** (*str*, default: ``height_trace``)
  Which channel to display.

- **--square-pixels**
  Resample non-square pixels to square pixels when the file is loaded (see
  :ref:`pixel-sizes`).

- **--processing** (*str*)
  Inline processing pipeline, e.g. ``"remove_plane;gaussian_filter:sigma=2.0"``.
  Mutually exclusive with ``--processing-file``.

- **--processing-file** (*YAML/JSON*)
  Path to a processing YAML file with the steps to run.

  With either option, the steps are not run when the window opens: they run when you
  click the **Apply Filters (F)** button or press the **F** key. Without either option,
  the button and key run a built-in default pipeline: plane removal and quadratic
  flattening; a mask of pixels more than 0.5 standard deviations above the mean; row
  median alignment and quadratic flattening, both fitted to the unmasked pixels; then
  the mask is cleared and the median height set to zero
  (``playnano.utils.constants.default_steps_with_kwargs``). Each press starts from the
  raw data, so pressing F again gives the same result.

- **--output-folder** (*str*) / **--output-name** (*str*)
  Base folder/name for exports created from the GUI.

- **--scale-bar-nm** (*int*, default=100)
  Length of the scale bar drawn on images (set ``0`` to disable).

- **--zmin**, **--zmax** (*float* or *str*, optional)
  Initial display z-limits. Use the string ``"auto"`` to automatically set 1st / 99th percentiles.

- **--cmap** (*str*, default: ``afm_brown``)
  Initial colormap for the viewer and animated exports.

- **--fps** (*float*, optional)
  Initial frame rate in the viewer. If it is not given, the frame rate is calculated from
  the frame timestamps (or ``line_rate``) in the file's metadata, so the video plays in
  real time. Recordings slower than 1 frame per second, and files without timing
  information, play at 5 frames per second.

Main window
-----------

.. image:: images/GUI_window.png
   :alt: playNano GUI
   :width: 420px
   :align: center

- **Viewer Panel (left)** - rendered AFM frames (raw or processed) with overlays.
  Playback controls and filter buttons are located below the viewer.

- **Right-side tabs** - includes:

  - **Z-Scale Histogram** with draggable vertical lines and spin-boxes for zmin (red) and zmax (blue).
  - **Colormap Selection** for viewer and exports.
  - **Animated Export**: choose raw/processed and save an annotated animated GIF, video or image sequence.
  - **Data Export**: pick formats (NPZ, OME-TIFF, HDF5) and export raw or processed data.

Keyboard shortcuts
^^^^^^^^^^^^^^^^^^

- **Space** - play / pause
- **F** - apply filters (run configured processing pipeline)
- **R** - toggle raw / processed view
- **G** - export the current view as a GIF (honours timestamp/scale settings)
- **E** - export data (NPZ / OME-TIFF / HDF5) in the checked formats

Raw vs Processed data behaviour
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- If the loaded stack contains a saved ``"raw"`` snapshot (e.g. when loading a bundle),
  the GUI treats that snapshot as the unprocessed data and ``stack.data`` as the
  processed/flattened frames. Otherwise ``stack.data`` is considered the raw frames.
- Applying filters (the **Apply Filters (F)** button or the **F** key) runs the processing
  pipeline and updates the processed view. After applying filters, the GUI switches to the
  processed view by default, and export options for processed data become available.


Export behaviour & filenames
----------------------------

- **Animated data**: (GIF, MP4, AVI, folder of PNGs) - the exported file/folder name / save location
  is derived from ``--output-name`` / ``--output-folder`` respectively or defaults to an ``output``
  subfolder in the working directory. Timestamps are drawn from the frame metadata when it is
  available.
- **Data bundles**: (NPZ, OME-TIFF, HDF5) - exports include processing metadata, provenance information,
  and snapshots (raw + intermediate processed steps, when available).
- **Provenance file**: every export also writes ``<name>_provenance.yaml`` beside it (inside the folder
  for PNG frames), recording the input file, the processing steps, the export settings and the software
  versions, with the ``playnano`` commands that re-make the export (see :ref:`export-provenance-file`).
  The GUI always writes it; ``playnano process --no-provenance`` is the way to turn it off.

Animated export annotations and frame rate
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Any visual annotations you see in the viewer are **burned into** exported GIFs,
videos and exported frame sequences (other than the RAW label). That means the exported animation reflects
the current viewer display - it is not an independent overlay file.

For GIF and video exports the frame rate of the export reflects whatever the current FPS value in the
playback control is.

What is included
~~~~~~~~~~~~~~~~

- **Timestamps** - if the ``Show Timestamp`` checkbox is enabled, the frame
  timestamp displayed in the viewer will be drawn into every exported frame.
- **Scale bar** - if the ``Show Scale Bar`` checkbox is enabled, the scale bar
  and the current ``--scale-bar-nm`` length are drawn into the video/frame sequence.
- **Raw / Processed selection** - the exported animation uses whichever source (raw or
  processed) is selected in the animated data export radio buttons and rendered with the
  selected colormap.
- **Current z-range** - the exported animation uses the zmin / zmax values visible in the
  histogram / spinboxes at the time of export. If you have adjusted the draggable
  lines or spinboxes, the exported frames reflect those settings.

How to control annotations
~~~~~~~~~~~~~~~~~~~~~~~~~~

- Use the viewer checkboxes to toggle annotations before export:

  - Uncheck **Show Timestamp** to remove timestamps from the exported animation.
  - Uncheck **Show Scale Bar** (or set ``--scale-bar-nm`` to ``0``) to remove the scale bar.
- Choose **Save Raw** or **Save Processed** in the animated data export panel to pick the data source.

  - The *RAW* label that appears in the viewer when raw data is selected is not included in the exported animation.
- Use the histogram or spinboxes to set the precise z-range that will be used in the exported animation.

Troubleshooting & tips
----------------------

- **PySide6 installation**: the GUI uses ``PySide6-Essentials`` from PyPI, which
  ``python -m pip install "playnano[gui]"`` installs for you. If ``playnano play`` says the GUI
  needs PySide6, playNano was installed without the ``gui`` extra; run that command. Avoid also installing ``pyside6`` from
  conda-forge in the same environment; see :doc:`installation` for how to fix an
  environment that has both.

- **Headless Linux / CI**: GUI tests or GUI runs on headless systems require a
  virtual framebuffer (``xvfb-run``) or setting up an off-screen QPA platform plugin.

- **GIF export issues**: check the console output. Exports do not need timing metadata;
  without frame timestamps, the timestamp annotation shows frame numbers instead.

Notes & links
-------------

- See :doc:`processing` for processing steps and masks used by the GUI.
- See :doc:`exporting` for details on GIF and data bundle exports.
- See :doc:`cli` for the full list of CLI options and non-GUI modes.
