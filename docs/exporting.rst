.. _exporting:

Exporting Data
==============

**playNano** supports saving processed AFM video stacks and analysis results
in several interoperable formats. Exports can include raw data, processed
frames, masks, provenance, and optional animated visualisations.

Overview
--------

Data can be exported using the **command-line interface (CLI)** or from Python
using the functions in :mod:`playnano.io.export_data` and
:mod:`playnano.io.gif_export`.

Exports fall into two categories:

- :ref:`export-animated` — annotated visual outputs for presentation and communication
  (:ref:`export-gif`, :ref:`export-video`, :ref:`export-image-sequence`).
- :ref:`export-data` — structured data bundles for analysis, archiving, and round-trip
  reconstruction (:ref:`export-ome-tiff`, :ref:`export-npz`, :ref:`export-hdf5`).

.. _format-comparison:

Format Comparison
-----------------

The following table summarises the key features of each export format. Every
export also writes a :ref:`provenance file <export-provenance-file>` beside it.

+------------------+---------+----------------+-----------+---------------------------+-------------+
| Format           | Raw     | Processed Data | Masks     | Provenance / Metadata     | Annotations |
+==================+=========+================+===========+===========================+=============+
| GIF              | Yes     | Yes            | No        | Provenance file only      | Yes         |
+------------------+---------+----------------+-----------+---------------------------+-------------+
| MP4/AVI          | Yes     | Yes            | No        | Provenance file only      | Yes         |
+------------------+---------+----------------+-----------+---------------------------+-------------+
| PNG (folder)     | Yes     | Yes            | No        | Provenance file only      | Yes         |
+------------------+---------+----------------+-----------+---------------------------+-------------+
| OME-TIFF         | Yes     | Yes            | No        | Yes (TIFF tag 65000)      | No          |
+------------------+---------+----------------+-----------+---------------------------+-------------+
| NPZ              | Yes     | Yes            | Yes       | Full                      | No          |
+------------------+---------+----------------+-----------+---------------------------+-------------+
| HDF5             | Yes     | Yes            | Yes       | Full, hierarchical        | No          |
+------------------+---------+----------------+-----------+---------------------------+-------------+

.. _exporting-cli:

Using the CLI
-------------

Exports are most commonly produced when running the ``process`` subcommand.
You can specify one or more export formats and control filenames and output
directories with these options:

.. code-block:: bash

   playnano process input_folder --export npz,h5 --make-gif \
       --output-folder exports --output-name test_stack

CLI Flags
^^^^^^^^^

- ``--export`` — Comma-separated formats: ``tif``, ``npz`` and/or ``h5`` (for example ``--export npz,h5``).
- ``--make-gif`` — Generate an annotated GIF.
- ``--output-folder`` — Destination directory (default: ``output/``).
- ``--output-name`` — Base name for exported files (default: derived from input).

The visual export annotations can be further customised using ``--scale-bar-nm``,
``--zmin``, and ``--zmax`` options; see :ref:`export-animated` for details.

The frame rate can be set using ``--fps``, in frames per second; the default is 5.0.

For full syntax, see :doc:`cli`.
Files can also be exported from the GUI window; see :doc:`gui` for details.

**Example**

.. code-block:: bash

   playnano process sample_data --processing "remove_plane" \
       --export tif,npz,h5 --output-folder exports --output-name test_stack

This processes an AFM stack using the ``remove_plane`` filter and exports
OME-TIFF, NPZ, and HDF5 bundles to ``exports/``.

**Example output structure**

.. code-block:: text

   exports/
    ├── test_stack_filtered.ome.tif
    ├── test_stack_filtered.npz
    └── test_stack_filtered.h5

Files include the suffix ``_filtered`` when exported from a processed stack.
Add ``--make-gif`` to the same command to also write ``test_stack_filtered.gif``.
To export the data as loaded, for example to convert a file to OME-TIFF, leave out
``--processing``. After processing, the CLI exports only the processed data; to export
the raw snapshot of a processed stack, use ``raw=True`` in Python (see :ref:`export-data`)
or the GUI. All data exports store heights as 32-bit floats.


.. _export-animated:

Animated Exports
----------------

GIF, video, and image sequence exports are designed for presentation,
communication, and visual inspection. All three support frame annotations
(timestamps and scale bars) and share a common approach to colourmap and
z-scale configuration.

.. _export-colourmaps:

Colourmaps and Z-Scale
^^^^^^^^^^^^^^^^^^^^^^

All animated exports use ``afm_brown`` as the default colourmap — a perceptually
linear, monotone-lightness map developed for playNano that avoids the brightness
discontinuities and dark plateaus common in traditional AFM colourmaps. Any
``matplotlib``-registered colourmap can be used instead, including playNano's
native maps ``playnano_gold`` and ``classic_afm``.

The z-scale is automatically set to the 1st and 99th percentiles of the data
by default, but can be overridden with explicit ``zmin`` and ``zmax`` values.
Within the GUI, both the colourmap and z-scale can be adjusted interactively
before export, and the exported file reflects those settings.

See :ref:`colormaps` for full details on the native colourmaps.


.. _export-gif:

GIF Export
^^^^^^^^^^

**Format:** ``.gif`` (annotated animation)

:func:`playnano.io.gif_export.export_gif` creates annotated GIFs.

GIF exports provide a compact visualisation of the AFM video or processed
stack, suitable for quick inspection and presentation.

**Annotations**

- **Timestamps** — derived from frame metadata.
- **Scale bar** — physical calibration (default 100 nm) derived from per-frame pixel size metadata.

GIF Export Options (CLI)
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   playnano process input_folder --make-gif --output-name my_video \
       --scale-bar-nm 50 --zmin auto --zmax auto --cmap playnano_gold

**Flags**

- ``--make-gif`` — Generate an animated GIF after processing.
- ``--scale-bar-nm`` — Integer length of the scale bar in nanometres (default: 100).
- ``--zmin`` — Minimum z-scale value; float or ``auto`` (default: auto).
- ``--zmax`` — Maximum z-scale value; float or ``auto`` (default: auto).
- ``--cmap`` — Name of the colormap to use (default: ``afm_brown``).
- ``--fps`` — Frame rate in frames per second (default: 5.0).
- ``--draw-ts`` — Draw each frame's timestamp (off by default in the CLI).

GIFs can be combined with the usual ``--export`` options to produce NPZ, HDF5,
or TIFF bundles simultaneously.

**Example**

.. code-block:: bash

   playnano process sample_data --processing "remove_plane" \
       --make-gif --output-name test_stack --scale-bar-nm 150 --zmin 0 --zmax 20

Programmatic GIF Export
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from playnano.io.gif_export import export_gif

   export_gif(
       stack,
       make_gif=True,
       output_folder="exports",
       output_name="sample",
       scale_bar_nm=100,
       fps=6.0,
       cmap_name="classic_afm",  # any matplotlib-registered colormap
       zmin="auto",
       zmax="auto",
       draw_ts=False,
       draw_scale=True,
   )


.. _export-video:

Video Export
^^^^^^^^^^^^

**Format:** ``.mp4`` or ``.avi`` (annotated video)

:func:`playnano.io.video_export.export_video` creates annotated videos.

Video exports provide a high-quality visualisation of the AFM video or
processed stack, suitable for publication and presentation. Videos can be exported in MP4 or AVI
format, and support the same annotations and colourmap options as GIFs.

**Annotations**

- **Timestamps** — derived from frame metadata.
- **Scale bar** — physical calibration (default 100 nm) derived from per-frame pixel size metadata.

Video Export Options (CLI)
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   playnano process input_folder --make-video --output-name my_video \
       --scale-bar-nm 50 --zmin auto --zmax auto --cmap playnano_gold

**Flags**

- ``--make-video`` — Generate a video after processing. The default format is MP4; give
  a format to change it, for example ``--make-video avi``.
- ``--scale-bar-nm`` — Integer length of the scale bar in nanometres (default: 100).
- ``--zmin`` — Minimum z-scale value; float or ``auto`` (default: auto).
- ``--zmax`` — Maximum z-scale value; float or ``auto`` (default: auto).
- ``--cmap`` — Name of the colormap to use (default: ``afm_brown``).
- ``--fps`` — Frame rate in frames per second (default: 5.0).
- ``--draw-ts`` — Draw each frame's timestamp (off by default in the CLI).

Programmatic Video Export
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from playnano.io.video_export import export_video

   export_video(
       stack,
       make_video=True,
       output_folder="exports",
       output_name="sample",
       fmt="mp4",  # or "avi"
       cmap_name="playnano_gold",  # any matplotlib-registered colormap
       scale_bar_nm=100,
       fps=6.0,
       zmin="auto",
       zmax="auto",
       draw_ts=True,
       draw_scale=True,
   )


.. _export-image-sequence:

Image Sequence Export
^^^^^^^^^^^^^^^^^^^^^

**Format:** ``.png`` (individual frames in a folder)

Image sequence exports save each frame of the AFM video or processed stack as
a separate PNG file. This is useful for extracting specific frames for
publications or for importing into external tools.

**Annotations**

- **Timestamps** — derived from frame metadata; drawn onto each frame if enabled in the GUI.
- **Scale bar** — physical calibration (default 100 nm) derived from per-frame pixel size metadata;
  drawn onto each frame if enabled in the GUI.

Image Sequence Export Options (CLI)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   playnano process input_folder --make-sequence --output-name my_frames \
       --scale-bar-nm 50 --zmin auto --zmax auto --cmap playnano_gold

**Flags**

- ``--make-sequence`` — Generate an image sequence after processing (PNG).
- ``--scale-bar-nm`` — Integer length of the scale bar in nanometres (default: 100).
- ``--zmin`` — Minimum z-scale value; float or ``auto`` (default: auto).
- ``--zmax`` — Maximum z-scale value; float or ``auto`` (default: auto).
- ``--cmap`` — Name of the colormap to use (default: ``afm_brown``).

Programmatic Image Sequence Export
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from playnano.io.image_sequence_export import export_image_sequence

   export_image_sequence(
       stack,
       make_sequence=True,
       output_folder="exports",
       output_name="sample",
       fmt="png",  # or "jpg"
       cmap_name="viridis",  # any matplotlib-registered colormap
       scale_bar_nm=100,
       zmin=0,
       zmax=3,
       draw_ts=True,
       draw_scale=True,
   )


.. _export-data:

Data Exports
------------

HDF5, NPZ, and OME-TIFF exports are designed for data archiving, round-trip
reconstruction, and interoperability with external analysis tools. These formats
do not include visual annotations but carry structured data, masks, and provenance.

.. note::

   Image data is saved as float32. Filters work in float64, so a reloaded
   bundle can differ from the in-memory result by about 1 part in 10\ :sup:`7`
   (about 1e-7 nm for heights of a few nm). Results computed from a reloaded
   bundle are reproducible from that bundle, but may differ from the original
   session in the last digits.

With ``raw=True`` (Python only), all three formats save the
unprocessed frames with the frame metadata and timestamps from before any frames
were removed.


.. _export-ome-tiff:

OME-TIFF Export
^^^^^^^^^^^^^^^

**Format:** ``.ome.tif`` (single multi-frame image stack)

:func:`playnano.io.export_data.save_ome_tiff_stack` exports OME-TIFF files.

The OME-TIFF export stores the processed AFM video as a single stack of frames
in a format compatible with ImageJ, Fiji, Bio-Formats, and general image
analysis tools.

.. note::

   Since the OME-TIFF metadata schema only contains a single value for
   ``PhysicalSizeX`` / ``PhysicalSizeY`` for all images in a stack, all frames
   must share the same ``frame_pixel_size_nm`` (X) and ``frame_pixel_size_y_nm``
   (Y) values in their ``frame_metadata`` dictionaries. The two can differ:
   non-square pixels are saved as they are, and are found again when the file
   is loaded.

**Contents**

- Each frame stored as a TIFF plane.
- Global metadata including the X and Y pixel sizes, timestamps, and channel name.
- OME-XML header describing acquisition.

**Use cases**

- Visualisation and measurement in ImageJ/Fiji.
- Conversion to other microscopy formats.
- Sharing of processed image stacks.

Programmatic OME-TIFF Export
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from pathlib import Path
   from playnano.io.export_data import save_ome_tiff_stack

   save_ome_tiff_stack(Path("exports/stack_filtered.ome.tif"), stack)
   save_ome_tiff_stack(Path("exports/stack_raw.ome.tif"), stack, raw=True)

.. note::

   OME-TIFF exports contain only a single stack. Derived data such as masks or
   filtered layers are not included; use :ref:`export-hdf5` or :ref:`export-npz`
   for multi-layer outputs.


.. _export-npz:

NPZ Export
^^^^^^^^^^

**Format:** ``.npz`` (NumPy compressed archive)

:func:`playnano.io.export_data.save_npz_bundle` exports NPZ bundles.

**Contents**

- ``data`` — raw or processed image stack.
- ``processed__<step>`` — processed frame arrays, including ``processed__raw``.
- ``masks__<mask>`` — Boolean mask arrays.
- ``timestamps`` — frame times in seconds.
- ``frame_metadata_json`` — per-frame metadata including timestamps and pixel sizes in nanometres.
- ``provenance_json`` — full processing and analysis history.
- ``state_backups_json`` — saved frame metadata from before any frames were removed
  (present when the stack has it).
- ``pixel_size_nm`` — pixel size in nanometres.
- ``channel`` — data channel name.

**Example structure**

.. code-block:: text

   channel
   data
   frame_metadata_json
   masks__step_2_mask_threshold
   pixel_size_nm
   processed__raw
   processed__step_1_remove_plane
   provenance_json
   state_backups_json
   timestamps

Programmatic NPZ Export
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from pathlib import Path
   from playnano.io.export_data import save_npz_bundle

   save_npz_bundle(Path("exports/stack_filtered.npz"), stack)
   save_npz_bundle(Path("exports/stack_raw.npz"), stack, raw=True)

**Reloading**

.. code-block:: python

   from playnano.io.data_loaders import load_npz_bundle

   stack = load_npz_bundle("exports/stack_filtered.npz")


.. _export-hdf5:

HDF5 Export
^^^^^^^^^^^

**Format:** ``.h5`` (hierarchical data container)

:func:`playnano.io.export_data.save_h5_bundle` exports HDF5 bundles.

**Contents**

- ``/data`` — raw or processed image stack.
- ``/processed/<step>`` — processed frame arrays, including ``/processed/raw``.
- ``/masks/<mask>`` — Boolean masks.
- ``/timestamps`` — frame times in seconds.
- ``/frame_metadata_json`` — per-frame metadata including timestamps and pixel sizes in nanometres.
- ``/provenance_json`` — full processing and analysis history.

**Attributes**

- ``pixel_size_nm`` — pixel size in nanometres for the first frame (usually consistent across frames).
- ``channel`` — channel name.

**Example structure**

.. code-block:: text

   /data
   /processed/raw
   /processed/step_1_remove_plane
   /masks/step_2_mask_threshold
   /timestamps
   /frame_metadata_json
   /provenance_json
   .attrs:
     pixel_size_nm
     channel

Programmatic HDF5 Export
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from pathlib import Path
   from playnano.io.export_data import save_h5_bundle

   save_h5_bundle(Path("exports/stack_filtered.h5"), stack)
   save_h5_bundle(Path("exports/stack_raw.h5"), stack, raw=True)

**Reloading**

.. code-block:: python

   from playnano.io.data_loaders import load_h5_bundle

   stack = load_h5_bundle("exports/stack_filtered.h5")


Advanced / Programmatic Usage
-----------------------------

Unified Data Export
^^^^^^^^^^^^^^^^^^^

Use :func:`~playnano.io.export_data.export_bundles` to export multiple formats
in a single call.

.. code-block:: python

   from pathlib import Path
   from playnano.io.export_data import export_bundles

   export_bundles(
       afm_stack=stack,
       output_folder=Path("exports"),
       base_name="my_stack",
       formats=["tif", "npz", "h5"],
       raw=False,
   )

Use ``raw=True`` to export unprocessed snapshots only.


Notes
^^^^^

- NPZ and HDF5 exports contain processed layers, masks, timestamps, and full
  provenance for round-trip reconstruction.
- OME-TIFF is primarily for viewing in ImageJ/Fiji and does not include masks
  or processed layers.
- Use HDF5 for reproducible workflows and archiving.
- Use NPZ for lightweight interoperability within Python.
- GIFs and videos are primarily for communication, figures, and quick inspection.


Provenance Tracking
^^^^^^^^^^^^^^^^^^^

All data exports include a provenance record that lists:

- Each processing (and analysis) step, its parameters, version and timestamp.
- The environment: Python, operating system, and playNano and dependency versions.

The record inside the bundle does not include input or output file names. When a
bundle is loaded again, the file it was read from is added under ``bundle``. The
:ref:`provenance file <export-provenance-file>` written beside every export adds the
input file with its hash and the exported files with theirs.

Provenance is stored in ``provenance_json`` (NPZ/HDF5) or as JSON in TIFF tag 65000
(OME-TIFF), and is available in Python as ``AFMImageStack.provenance``.

.. _export-provenance-file:

Provenance file
---------------

Every export, from the CLI, the wizard, the GUI or the ``export_*`` functions in
Python, also writes ``<name>_provenance.yaml`` next to the exported file (inside the
folder for an image sequence). It says where the data came from, what was done to it and what was
exported, so a figure or movie can be traced back to its data and settings. It is
written to be read from the top; the full record for software is at the end, under
``details``.

To turn it off, use ``--no-provenance`` with ``playnano process``, or
``write_provenance=False`` with the ``export_*`` functions. The ``save_*`` functions
that write one data file (:func:`~playnano.io.export_data.save_ome_tiff_stack`,
:func:`~playnano.io.export_data.save_npz_bundle`,
:func:`~playnano.io.export_data.save_h5_bundle`) and the particle-region exports
write none; OME-TIFF, NPZ and HDF5 files also hold the stack's provenance inside.
The results of ``playnano analyze`` get no provenance file: their HDF5 and JSON
files hold the analysis record.

Exports with the same name share one provenance file: ``playnano process data.jpk
--export tif,npz --make-gif --output-name run`` writes ``run_filtered.ome.tif``,
``run_filtered.npz`` and ``run_filtered.gif``, and one ``run_filtered_provenance.yaml``
listing all three. A later export with the same name, from the same run or a later
one, adds itself to the file when the input file, channel, frames, processing,
analysis and software versions (Python and packages) are the same; the time each
step ran and the operating system are not compared. Otherwise the file is replaced,
with a warning.

An image sequence's entry lists the images that export wrote. Images left in the
folder by an earlier export, for example of more frames, are not listed, and a
warning says how many there are and names the first.

If the input is a folder, each frame file directly in it (``.jpk``, ``.spm``,
``.001`` ...) is hashed; other files, such as exports saved inside it, are left
out. A stack made in memory has no input file to hash, and ``note`` says so.

An example, with the full record shortened:

.. code-block:: yaml

   # playNano provenance for demo_filtered.h5, demo_filtered.gif.
   # What went in, what was done to it and what came out.
   # 'filters' and 'analysis' can be given to --processing-file and
   # --analysis-file. To re-make the processed files in a folder
   # 'reproduced', run from this folder:
   #   playnano process /data/sample_0.h5-jpk --channel height_trace --processing-file demo_filtered_provenance.yaml --export h5 --make-gif --cmap afm_brown --zmin auto --zmax auto --fps 5.0 --scale-bar-nm 100 --output-folder reproduced --output-name demo

   schema_version: 1
   written_at: '2026-12-15T00:34:05.401841Z'
   input:
     path: /data/sample_0.h5-jpk
     size_bytes: 2244063
     sha256: b8bc4efcbbd3678987c2317852351c22c58b7a1fb2cc800ce55d23b51e7f73ca
   channel: height_trace
   filters:
     - name: remove_plane
     - name: mask_threshold
       threshold: 1.0
     - name: polynomial_flatten
       order: 2
     - name: clear
     - name: gaussian_filter
       sigma: 1.0
   outputs:
     - file: demo_filtered.gif
       format: gif
       sha256: e8591951b609e307589ca1e5ff104512c657cf72a512caa9b6258d4faf5b316a
       export_settings:
         format: gif
         cmap: afm_brown
         zmin: auto
         zmax: auto
         fps: 5.0
         scale_bar_nm: 100
         draw_timestamp: false
         font_scale: 2.0
         raw: false
       data:
         raw: false
         channel: height_trace
         pixel_size_nm: 1.171875
         n_frames: 4
         frame_shape: [128, 128]
         time_range_s: [0.0, 9.825]
       written_at: '2026-12-15T00:34:05.401841Z'
   software:
     playnano: 0.6.0
     python: 3.12.4

   # The full record, for software: every step's version and source, and the environment.
   details:
     acquisition: {}
     processing:
       steps:
         - index: 1
           name: remove_plane
           params: {}
           step_type: filter
           version: 0.1.1
           source: playnano
           source_version: 0.6.0
           ...
       packages:
         playnano: 0.6.0
       custom_steps: []
     environment:
       python_version: 3.12.4 ...
       playnano_version: 0.6.0
       ...

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Contents
   * - ``schema_version``
     - Version of this layout (currently 1).
   * - ``written_at``
     - When the file was last written (UTC).
   * - ``input``
     - The input file's path, size and SHA-256 hash. For a folder, ``files`` gives
       each frame file's name, size and hash. If the input no longer exists, or is
       a folder with no frame files, the hash is skipped and ``note`` says so.
   * - ``channel``
     - The channel that was exported.
   * - ``square_pixels``
     - ``true`` if the frames were resampled to square pixels when loaded
       (``--square-pixels``); left out otherwise.
   * - ``already_applied``
     - Only when the input is a playNano OME-TIFF, NPZ or HDF5 file: the steps
       already in its data, which are not run again. NPZ and HDF5 files of
       processed data keep their raw layer, so their own steps stay in
       ``filters`` and run again from it; steps from before a slice, and all the
       steps of an OME-TIFF file, are already applied. Saved files record
       ``saved_data`` (``raw`` or ``processed``); for a file of raw data, the
       steps not applied to it are under ``details`` as ``steps_not_applied``.
   * - ``filters``
     - The processing steps in order, each with its name and the parameters it was
       given: the layout of a processing file (see :ref:`rerun-workflow`). A slice
       of the stack in Python (``stack[10:40]``) is a ``select_frame_range`` step.
       A slice with a step or in reverse (``stack[::2]``) is a custom step,
       ``frame_slice``, listed under ``custom_steps_not_rerun``: ``playnano
       reproduce`` cannot re-run it.
   * - ``custom_steps_not_rerun``
     - Custom steps (added in Python with ``fn=``), which are not in ``filters``;
       left out when there are none.
   * - ``analysis``
     - The analysis steps in order, with their parameters, when analysis was run:
       the layout of an analysis file.
   * - ``outputs``
     - One entry per exported file: ``file``, ``format``, ``sha256`` (for an image
       sequence, ``files`` with each image's hash), ``export_settings`` (colour map,
       z-range, frame rate, scale bar, timestamps on or off, raw or processed,
       annotation size ``font_scale``), ``data`` (``raw``: whether the raw snapshot
       was exported; channel, pixel size, Y pixel size where frames have one,
       ``pixel_size_range_nm`` where frames' pixel sizes differ, number of frames,
       frame shape, first and last frame time) and ``written_at``.
   * - ``software``
     - playNano and every other package that supplied a step, with their versions,
       and the Python version.
   * - ``details``
     - The full record: ``acquisition`` (details recorded when the file was
       loaded), ``processing`` (every step's record, with its version and the
       package it came from, ``packages`` and ``custom_steps``), ``analysis`` (the
       analysis step records; the results themselves are in the exported data),
       ``environment`` (Python, platform, playNano and dependency versions used for
       processing) and, if different, ``export_environment`` (the same, for the
       software that wrote the export).

Only the parameters given to each step are recorded; a step's other parameters
take their default values.

In Python, :func:`playnano.io.provenance.build_export_provenance` returns the
record with its sections at the top level, and :meth:`AFMImageStack.export_processing_log
<playnano.afm_stack.AFMImageStack.export_processing_log>` writes it as JSON
(without ``outputs``) to a file of your choice.

.. _rerun-workflow:

Re-running a workflow
---------------------

A provenance file's ``filters`` and ``analysis`` lists have the same layout as a
processing file and an analysis file, and the rest of the file is ignored when it
is read as one. So the provenance file itself can be given to ``--processing-file``
and ``--analysis-file``:

.. code-block:: bash

   playnano process data.h5-jpk --channel height_trace \
       --processing-file run_filtered_provenance.yaml --make-gif

``playnano reproduce`` reads a provenance file, checks it and prints the commands
that re-make its processed exports, with the recorded input file, channel and export
settings. The commands are always ``playnano`` CLI commands, built from the recorded
steps and settings, whether the exports were made with the CLI, the wizard, the GUI
or Python. The commands write to a folder ``reproduced`` in the folder they are run
from, so they do not write over the files they re-make, and the
``--processing-file`` path is the one given to ``reproduce``:

.. code-block:: bash

   playnano reproduce output/run_filtered_provenance.yaml

- If the processing used custom steps (added in Python with ``fn=``), it stops and
  names them: they cannot be re-run from a file.
- If a package that supplied steps is not installed, or is installed at another
  version, it says so (with the ``pip install`` command for a missing one).
- When analysis was run, it also prints a ``playnano analyze`` command for the
  processed HDF5 file the first command writes, saving ``<name>_analysis.json`` and
  ``<name>_analysis.h5``.
- It warns about anything the commands cannot re-make exactly: exports of raw
  data; an input file that already holds processed data; an input that was not
  hashed when exported (missing then, or a folder with no AFM frame files, as for
  a stack made in Python), so check it holds the data; export settings
  ``playnano process`` has no option for (a z-range of None, JPEG images, a scale
  bar that is not a whole number, another annotation size); and
  GIF, video and image files exported with different settings. The same notes are
  at the top of the provenance file.
- ``--workflow-file steps.yaml`` also writes the processing and analysis steps to a
  file of their own. A processing log from ``export_processing_log`` has no
  ``filters`` list, so for one this file is always written, as
  ``<name>_workflow.yaml`` beside it.

A re-run uses the installed versions' defaults for any parameter that was not
given, so install the versions listed under ``software`` to get the same result.

The commands are quoted for bash and PowerShell; on Windows, run them in
PowerShell rather than ``cmd.exe``.

In Python, :func:`playnano.io.provenance.workflow_from_provenance` returns the steps,
:func:`playnano.io.provenance.write_workflow_file` writes them,
:func:`playnano.io.provenance.rerun_commands` returns the commands and
:func:`playnano.io.provenance.rerun_notes` what they cannot re-make exactly.
