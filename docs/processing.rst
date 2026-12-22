Processing
==========

Overview
--------

The ``playnano.processing`` subpackage provides tools for processing AFM time-series
data for viewing and analysis. It includes functions for levelling, filtering,
masking, alignment, and trimming. These
:doc:`operations <processing-operations-reference>` are modular and composable,
allowing reproducible pipelines tailored to specific datasets and goals.

Processing is coordinated by
:class:`~playnano.processing.pipeline.ProcessingPipeline`, which manages the
reproducible and provenance-tracked transformation of an
:class:`~playnano.afm_stack.AFMImageStack`. A pipeline consists of an ordered list
of steps, where each step defines an operation and its parameters. Steps are executed
sequentially, and all parameters, versions, and outputs are logged for traceability.

This guide covers:

- CLI / GUI usage and examples
- Pipeline structure and step types
- Built-in processing operations and plugin support
- Programmatic usage
- What the pipeline records

See also the :doc:`cli`, :doc:`gui`, and :doc:`analysis` pages for related workflows.

CLI / GUI Usage
---------------

Processing can be applied directly from the CLI (``process`` subcommand) or in the
interactive GUI (``play`` command). In both cases, processing steps are defined using
a semicolon-separated string or a YAML file.

The ``--processing`` argument accepts a semicolon-separated list of steps. Each step is
the name of an operation (a filter, mask, video operation or stack edit), or ``clear`` to
reset the mask. Parameters follow the name after a colon, as comma-separated
``key=value`` pairs. For example:

.. code-block:: bash

   playnano process ./tests/resources/sample_0.h5-jpk \
       --processing "remove_plane;mask_threshold:threshold=1.5;row_median_align;gaussian_filter:sigma=2.0" \
       --export tif,npz \
       --make-gif \
       --output-folder ./results \
       --output-name sample_processed

Parameter values are read as Python values: ``2``, ``-2``, ``2.5`` and ``1e3`` are
numbers, ``true``/``false`` are booleans, ``none`` is ``None``, and lists or tuples
are written in brackets, for example ``drop_frames:indices_to_drop=[0,1]`` or
``intersection_crop:pad=(2,3)``. Anything else is text. To pass text that looks
like a number, quote it: ``name='1'``. ``--analysis-steps`` and values typed into
the ``wizard`` follow the same rules.

Alternatively, pipelines can be defined in YAML for better readability and reuse:

.. code-block:: yaml

   filters:
     - name: remove_plane
     - name: mask_threshold
       threshold: 2
     - name: polynomial_flatten
       order: 2
     - name: gaussian_filter
       sigma: 2.0

In YAML files, write numbers in scientific notation with a dot, such as ``1.0e3``;
YAML reads ``1e3`` as text.

Run it via:

.. code-block:: bash

   playnano process ./tests/resources/sample_0.h5-jpk \
       --processing-file pipeline.yaml \
       --export tif,npz \
       --make-gif \
       --output-folder ./results \
       --output-name sample_processed

Interactive pipeline creation is supported via the ``wizard`` subcommand:

.. code-block:: bash

   playnano wizard ./tests/resources/sample_0.h5-jpk \
       --output-folder ./results \
       --output-name processed_sample

Use ``save <filename-to_save>.yaml`` within the wizard to export the constructed
pipeline as YAML for reuse with ``--processing-file``.

Pipeline Structure and Step Types
---------------------------------

A :class:`~playnano.processing.pipeline.ProcessingPipeline` organizes transformations
into sequential steps applied to an
:class:`~playnano.afm_stack.AFMImageStack`. Each step performs a specific task such
as filtering, masking, or alignment and can be configured with parameters. Steps are
executed in order, and results are tracked with metadata to ensure reproducibility.

After execution, the :attr:`~playnano.afm_stack.AFMImageStack.data` attribute is
updated with the final processed array.

Running a pipeline again
^^^^^^^^^^^^^^^^^^^^^^^^

Every run starts from the raw data, so running a pipeline twice gives the same result
as running it once, and the provenance always describes how the current data was
made. Before the first step, the pipeline:

- starts from ``stack.processed["raw"]`` if it exists (from an earlier run, or a
  saved NPZ or HDF5 bundle), and otherwise saves the current data there first;
- puts back the frame metadata from before any frames were removed;
- removes the previous run's ``step_*`` results from ``stack.processed`` and
  ``stack.masks``.

This also applies to the **Apply Filters (F)** button in the GUI. A stack whose
provenance lists processing steps but which has no raw data (for example a slice,
``stack[10:40]``, of a processed stack) is processed from its current data, with a
warning, and the earlier step records are kept in
``stack.provenance["processing"]["earlier_steps"]``. A stack loaded from an OME-TIFF
file, or another file without its raw layer, lists the steps already in its data in
``steps_in_input_file`` instead.

Because each run starts from ``stack.processed["raw"]``, data set by hand with
``stack.data = ...`` after a run is not what the next run processes: make a new
:class:`~playnano.afm_stack.AFMImageStack` from it instead. Results in
``stack.analysis`` are kept, with a warning that they were computed from the earlier
data.

Operation Types
^^^^^^^^^^^^^^^

- **Filters (2D frame operations)** — modify individual frames (e.g. flattening,
  smoothing). Some filters can also accept a mask (if defined by a preceding mask
  operation) and masked regions are excluded automatically from the filter
  calculation.
- **Masks (2D binary operations)** — generate boolean masks to exclude regions from
  filters or analysis. Masks are combined via logical OR. Use ``clear`` to reset.
- **Video Processing (3D stack operations)** — apply transformations across full
  time-series stacks, such as alignment, drift correction or cropping. They may
  record metadata.
- **Stack Edits (AFMImageStack-level operations)** — remove frames (``drop_frames``,
  ``drop_frame_range``, ``select_frames``, ``select_frame_range``, ``drop_final_frames``). The helpers return
  the indices of the frames to drop, and the pipeline removes those frames and updates
  the metadata and timestamps to match. An edit that would remove every frame raises
  an error.

**Masks after cropping, alignment and frame removal.** A mask only fits the frames it
was made from. A video processing step that changes the frame size (``crop_square``,
``intersection_crop``, and ``align_frames`` or ``rolling_frame_align`` in any mode
with non-zero shifts, including ``pad``), ``align_frames`` and ``rolling_frame_align``
even when the size is unchanged, and every stack edit clear the active mask. If a
mask was active, a warning names the step and its record has ``mask_cleared: True``.
Add a mask after the step if later filters need one. Masks already stored in
``stack.masks`` are kept as they were made.

What each type of step takes and returns
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The pipeline checks every step's output. A step that breaks these rules stops the
run with :class:`~playnano.errors.ProcessingError` (see `When a step fails`_). The
same rules apply to built-in steps and plugins.

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Type
     - Called as
     - Must return
   * - Filter
     - ``fn(frame, **params)``, ``frame`` a 2D NumPy array
     - A NumPy array of numbers with **the same shape as** ``frame``.
   * - Masked filter
     - ``fn(frame, mask, **params)``, ``mask`` a 2D boolean array
     - As a filter. It takes the same parameters as the filter of the same name.
   * - Mask
     - ``fn(frame, **params)``
     - A **boolean** NumPy array with the same shape as ``frame`` (True marks
       features).
   * - Video processing
     - ``fn(stack, **params)``, ``stack`` a 3D NumPy array
       ``(n_frames, height, width)``
     - A 3D NumPy array with **the same number of frames**; height and width may
       change. Or a tuple ``(array, metadata_dict)``.
   * - Stack edit
     - ``fn(stack, **params)``
     - The indices of the frames to drop (a list or array of integers).

Output that :func:`numpy.asarray` converts to the required array (for example a
nested list) is accepted and converted, but steps should return NumPy arrays.

A filter can also be given each frame's metadata, such as its pixel size or time,
by having a ``frame_metadata`` parameter: see `Filters that use frame metadata`_.

**Frame size and pixel size.** Every frame of a stack has the same shape, so a
filter cannot change the frame size. Steps that crop frames are video processing
steps (for example ``crop_square`` and ``intersection_crop``). playNano assumes a
step does not change the pixel size: steps that resample frames (interpolation,
binning) would also have to update the pixel size, which is not supported yet.

**Frame count.** Only stack edits remove frames, because the pipeline then also
removes the frames' metadata and timestamps.

Step Naming and Provenance
^^^^^^^^^^^^^^^^^^^^^^^^^^

Each step is named as ``step_<index>_<operation_name>`` and its output is stored in
:attr:`~playnano.afm_stack.AFMImageStack.processed` (for data) or
:attr:`~playnano.afm_stack.AFMImageStack.masks` (for binary masks).

Provenance information is stored in ``stack.provenance["processing"]`` (see
:attr:`~playnano.afm_stack.AFMImageStack.provenance`) and includes:

- ``steps`` — ordered list of step records (parameters, versions, timestamps, etc.)
- ``keys_by_name`` — maps operation names to their snapshot keys.
- ``custom_steps`` — the custom steps used in the run (see `Custom steps`_), or an
  empty list.
- ``earlier_steps`` — only for stacks processed again without raw data, such as a
  slice (see `Running a pipeline again`_).
- ``steps_in_input_file`` and ``steps_not_applied`` — only for stacks loaded from a
  playNano OME-TIFF, NPZ or HDF5 file: the steps already in its data (including
  ``earlier_steps``, which are in its raw layer too), or, for a file of raw data, the
  steps that were not applied to it.

This ensures all transformations are traceable and reproducible.

Processing Operations
---------------------

Built-in Filters & Masks
^^^^^^^^^^^^^^^^^^^^^^^^

Several built-in filters and masks are available. Each takes a NumPy array and optional
parameters, returning either a processed float array (filters) or binary mask array
(masks).

See :doc:`processing-operations-reference` for a full list.

.. _plugins:

Plugins
^^^^^^^

Custom filters can be added via entry points under ``playnano.filters`` for 2D frame
operations or ``playnano.video_processing`` for 3D stack operations, by defining an
entry point in the package's ``pyproject.toml``. They then appear alongside the
built-in operations in the CLI, the wizard and Python pipelines.

A plugin must follow the rules for its type in
`What each type of step takes and returns`_:

- a ``playnano.filters`` plugin takes a 2D NumPy array and returns a NumPy array of
  numbers with the same shape;
- a ``playnano.video_processing`` plugin takes a 3D NumPy array and returns a 3D
  NumPy array with the same number of frames (or a tuple of that array and a
  metadata dict).

Parameters are passed as keyword arguments, and are checked against the function's
signature when the step is added, so give each parameter a name and a default. A
plugin that takes ``**kwargs`` accepts any parameter name, so misspelt names are not
caught. A plugin should raise an exception when it cannot process its input: the
pipeline stops and reports it, rather than recording a result that was not made.

Example ``pyproject.toml`` snippet:

.. code-block:: toml

   [project.entry-points."playnano.filters"]
   my_plugin = "my_pkg.module:my_filter"

   [project.entry-points."playnano.video_processing"]
   my_3D_plugin = "my_pkg.module:my_3D_filter"

Example plugin function:

.. code-block:: python

   import numpy as np


   def my_filter(frame: np.ndarray, sigma: float = 1.0) -> np.ndarray:
       """Return the frame smoothed with a Gaussian of width ``sigma`` pixels."""
       from scipy.ndimage import gaussian_filter

       return gaussian_filter(frame, sigma=sigma)  # same shape as frame

When the package with this plugin is installed in the same environment as **playNano**,
it appears in the same CLI/API list as the built-in filters.

A plugin cannot replace a built-in step: give it a name of its own. If an installed
plugin has the name of a built-in step, or two installed packages add steps with the
same name, playNano logs a warning naming the packages, leaves the name out of the
list of steps, and stops with the same message if the name is used (the CLI and the
wizard say so as soon as the step is given); all other steps still work. If a plugin cannot be
loaded (for example because a module it needs is missing), the error names its package
and suggests reinstalling it.

A plugin is a step like any other of its kind: a ``playnano.filters`` plugin is
recorded with ``step_type: "filter"`` and a ``playnano.video_processing`` plugin with
``step_type: "video_processing"``. Its record's ``source`` and ``source_version`` name
the package that installed it and that package's version (see
`What the pipeline records`_).

Write your own plugin
"""""""""""""""""""""

A plugin can be a small local package; it does not have to be published. For example,
a folder ``my-afm-steps`` containing:

.. code-block:: text

   my-afm-steps/
       pyproject.toml
       my_afm_steps/
           __init__.py

with ``my_afm_steps/__init__.py``:

.. code-block:: python

   import numpy as np

   __version__ = "0.1.0"


   def subtract_median(frame: np.ndarray, offset: float = 0.0) -> np.ndarray:
       """Subtract the frame's median height, then add ``offset`` (nm)."""
       return frame - np.nanmedian(frame) + offset

and ``pyproject.toml``:

.. code-block:: toml

   [build-system]
   requires = ["setuptools>=61"]
   build-backend = "setuptools.build_meta"

   [project]
   name = "my-afm-steps"
   version = "0.1.0"
   dependencies = ["numpy"]

   [project.entry-points."playnano.filters"]
   subtract_median = "my_afm_steps:subtract_median"

Install it into the environment that has playNano, from the folder above it:

.. code-block:: bash

   pip install -e my-afm-steps

``subtract_median`` can then be used like any built-in step, by name, in
``--processing``, processing files, the wizard and ``add_filter``. Keep the package
under version control and raise its version when the function changes, so results
can be traced to the code that made them.

These packages have the required entry points and can be installed to add steps:

- **pnanolocz** (``pip install pnanolocz``) — the NanoLocz levelling and automatic
  levelling routines (``pnanolocz_level``, ``pnanolocz_level_auto``).
  https://github.com/derollins/Python-Nanolocz-Library
- **afmlevel** (``pip install afmlevel``) — machine-learning levelling
  (``level_ml_bg``, ``level_ml_mask``, ``level_ml_bg_single``).
  https://github.com/mayatek1/afMLevel
- **playNano-plugins** (install from GitHub; not on PyPI) — extra filters and analysis
  modules, such as ``topostats_filter``. https://github.com/derollins/playNano-plugins

See :doc:`related-software` for more on these and other related projects.

Building a Pipeline with the Wizard
-----------------------------------

The processing pipeline can be defined in the CLI and run in the CLI or the GUI.

The **playNano** wizard allows processing pipelines to be built interactively.
To launch this you use the ``wizard`` subcommand followed by a path to the file you
are processing and flags that define the output folder and file name (see :doc:`cli`).
Once built the pipeline can be saved as yaml file that can be used in future runs or
run immediately within the wizard.

Run the wizard with:

.. code-block:: bash

  playnano wizard ./tests/resources/sample_0.h5-jpk --output-folder ./results --output-name processed_sample

Once the data is loaded, use the ``add`` command followed by the name of a filter, mask
or video operation to add steps to the pipeline. The wizard will then prompt you to enter optional or
required parameters. Once the pipeline is complete use the ``save`` with the path to a ``.yaml``
file to save the pipeline.

Once constructed and saved the processing pipeline that has been built can be run with the
``run`` command which will run the processing pipeline, step-by-step, with the configured
parameters. The wizard will then ask if you would like to export the processed data as ``.npz``,
``.h5`` or ``.ome-tiff`` and then if you would like to generate a ``.gif``.

Programmatic Usage
------------------

Use the :class:`~playnano.processing.pipeline.ProcessingPipeline` class directly for
custom pipelines:

.. code-block:: python

   from playnano.afm_stack import AFMImageStack
   from playnano.processing.pipeline import ProcessingPipeline

   stack = AFMImageStack.load_data("data/sample.h5-jpk", channel="height_trace")

   pipeline = ProcessingPipeline(stack)
   pipeline.add_filter("remove_plane")
   pipeline.add_mask("mask_threshold", threshold=2.0)
   pipeline.add_filter("gaussian_filter", sigma=1.0)
   pipeline.run()   # updates stack.processed and stack.data

After execution, the processed frames are available via ``stack.data``, and intermediate
snapshots can be accessed through ``stack.processed``.


Saved data & exports
--------------------

The processing system supports exporting processed results and snapshots to:

- **OME-TIFF** - multi-frame TIFF, compatible with ImageJ/Fiji.
- **NPZ** - numpy zipped archive containing arrays and metadata.
- **HDF5** - self-contained bundle including data, processed snapshots and provenance.
- **GIF** - annotated animated GIF (frame timestamps are drawn when available).

Use the CLI flags ``--export``, ``--make-gif``, ``--output-folder`` and ``--output-name`` to
control export behaviour (See :doc:`cli` for CLI flag details).

What the pipeline records
^^^^^^^^^^^^^^^^^^^^^^^^^

After execution, the following are available:

- ``stack.processed`` — processed frame snapshots keyed by step name
- ``stack.masks`` — boolean masks keyed by step name
- ``stack.provenance["processing"]`` — full step records and mappings. Each 2D
  filter's record has ``masked``: ``True`` when a mask was active and the filter's
  masked version ran (its ``masked_function``, ``version`` and ``function_module``
  are then those of the masked version), ``False`` when the filter ran on the whole
  frame, including when a mask was active but the filter has no masked version.
  A step that cleared the active mask has ``mask_cleared: True``. Custom steps also
  have ``function`` and ``code_sha256`` (see `Custom steps`_). Each record has:

  - ``step_type``: what kind of step it is: ``"mask"``, ``"filter"``,
    ``"video_processing"``, ``"stack_edit"`` or ``"clear"``. Plugins and custom steps
    have the kind of step they are.
  - ``version``: the step function's own version (set with ``@versioned_filter``), or
    ``None``.
  - ``source`` and ``source_version``: where the step came from. ``"playnano"`` and
    playNano's version for built-in steps; the name and version of the installed
    package for plugins (the top-level module and ``None`` if the plugin has no package);
    ``"custom"`` and ``None`` for custom steps.
  - ``source_editable: True`` if a plugin's package is installed in editable mode
    (``pip install -e``). Its recorded version may then not match the code that ran,
    and a warning says so once per run.

- ``stack.provenance["processing"]["packages"]`` — playNano and every package that
  supplied a step, with its version, for example ``{"playnano": "0.6.0", "pnanolocz": "0.3.1"}``: what
  needs installing to reproduce the run. Custom steps are listed separately in
  ``stack.provenance["processing"]["custom_steps"]``.
- ``stack.provenance["environment"]`` — runtime metadata (Python/OS/package versions)

These enable complete reproducibility and intermediate inspection.

Inspecting Results Programmatically
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

After running a processing pipeline, processed arrays, masks, and provenance information
are stored directly on the :class:`~playnano.afm_stack.AFMImageStack` object.
You can use the following commands to explore what was generated:

.. code-block:: python

   print(sorted(stack.processed.keys()))
   print(sorted(stack.masks.keys()))

   for step in stack.provenance["processing"]["steps"]:
       print(step["index"], step["step_type"], step["name"])

   for key in stack.provenance["processing"]["keys_by_name"].get("polynomial_flatten", []):
       arr = stack.processed[key]

.. code-block:: text

  ['raw', 'step_1_remove_plane', 'step_2_polynomial_flatten']
  ['step_3_mask_threshold']
  1 filter remove_plane
  2 filter polynomial_flatten
  3 mask mask_threshold

This output is for a pipeline of ``remove_plane``, ``polynomial_flatten`` and
``mask_threshold``: two filters and one mask, applied in sequence, plus the ``raw``
snapshot of the data before processing.
You can access a specific result directly:

.. code-block:: python

   flattened = stack.processed["step_2_polynomial_flatten"]
   print(flattened.shape)

which returns a NumPy array representing the processed frame or stack at that step.

When a step fails
-----------------

A pipeline checks each step when it is added, and stops at the first step that
fails when it runs:

- **A parameter the step does not accept, or a missing required parameter,**
  raises :class:`~playnano.errors.StepParameterError` (a :class:`TypeError`) from
  ``add_filter`` or ``add_mask``, listing the parameters the step accepts::

     >>> pipeline.add_filter("gaussian_filter", sigmaa=2)
     StepParameterError: Step 'gaussian_filter': got an unexpected keyword
     argument 'sigmaa'. Its parameters are: sigma.

- **A step that raises an error while running,** or returns something that breaks
  the rules in `What each type of step takes and returns`_ (for example ``None``),
  stops the run with
  :class:`~playnano.errors.ProcessingError`. The message names the step, and the
  frame for steps applied frame by frame; the original error is kept as
  ``__cause__``.
- **The stack is left as it was before the run:** its data, frame metadata,
  processed copies, masks and provenance are restored, so a failed step is never
  recorded as if it had succeeded.

On the command line, ``playnano process`` prints the message and exits with status
1; add ``--log-level DEBUG`` to see the traceback.

Advanced
--------

Custom steps
^^^^^^^^^^^^

A custom step runs a function of your own in a pipeline without packaging it as a
plugin. It is meant for trying out a new filter in your own code before making it a
`plugin <Write your own plugin_>`_, not for general use, and it has costs:

- the results depend on code that playNano cannot install, so others can only
  reproduce them if you share that code;
- provenance records only the function's name and a hash of its source, and a
  warning says so each time the pipeline runs;
- custom steps can only be used from Python, not from the command line, processing
  files, the wizard or the GUI.

For results others should reproduce, such as published figures, write a plugin.

A per-frame function is added with ``add_filter`` and ``fn``; a function of the whole
stack with ``add_video_processing``:

.. code-block:: python

   import numpy as np

   from playnano.processing.pipeline import ProcessingPipeline


   def subtract_median(frame, offset=0.0):
       return frame - np.nanmedian(frame) + offset


   def subtract_first_frame(stack):
       return stack - stack[0]


   (ProcessingPipeline(stack)
    .add_filter("remove_plane")
    .add_filter("subtract_median", fn=subtract_median, offset=1.0)
    .add_video_processing("subtract_first_frame", fn=subtract_first_frame)
    .run())

A custom step follows the same rules as a built-in step or plugin of its type (see
`What each type of step takes and returns`_): its parameters are checked when it is
added, its output is checked when it runs, a failure stops the run, and its result is
stored in ``stack.processed``. In addition:

- its name cannot be ``clear``, a built-in step or an installed plugin, so a custom
  step can never replace one; and one name can only be used for one function in a
  pipeline. Once added, it can be added again by name alone;
- its function cannot have a parameter called ``fn``;
- the mask is not passed to custom filters: they run on the whole frame and their
  record has ``masked: False``. A custom filter can make its own mask;
- a custom video step that changes the frame size clears the mask, as built-in steps
  do; one that moves frame content without changing the size cannot be detected, so
  add a new mask after it if later filters need one;
- custom masks and stack edits are not supported.

Its step record has ``source: "custom"``, ``function`` (module and name, for example
``"my_analysis.subtract_median"``), ``version`` (the function's ``__version__`` if it
has one) and ``code_sha256``, a SHA-256 hash of the function's source code. The hash
shows whether the code you have now is the code that ran; it covers only the
function's own source, not functions it calls, and is ``None`` when the source cannot
be read (for example a function made with ``exec``). Each custom step used is also
listed once in ``stack.provenance["processing"]["custom_steps"]``.

Filters that use frame metadata
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A filter (built-in, plugin or custom) that has a parameter called
``frame_metadata`` is called as ``fn(frame, frame_metadata=..., **params)``: for
each frame, the pipeline passes a copy of that frame's entry in
``stack.frame_metadata``. Use it when a filter needs to know something about the
frame, such as its pixel size, which can differ between frames. The keys the
readers fill are listed in ``FRAME_METADATA_KEYS`` in
:mod:`playnano.utils.io_utils`.

- ``frame_metadata`` cannot be given as a step parameter, and the wizard does
  not ask for it.
- The filter gets a copy, so changing it does not change the stack.
- Declare the keys the filter reads with
  :func:`~playnano.utils.decorators.uses_frame_metadata`. The pipeline then
  warns before running the filter if some frames lack one of them. This happens,
  for example, after reloading an OME-TIFF file, which keeps only times and pixel
  sizes.
- With a mask active, built-in filters that have a masked version run that
  instead, without the metadata.

For example, a median filter whose window is given in nanometres rather than
pixels:

.. code-block:: python

   from scipy.ndimage import median_filter

   from playnano.utils.decorators import uses_frame_metadata, versioned_filter


   @versioned_filter("0.1.0")
   @uses_frame_metadata("frame_pixel_size_nm")
   def median_nm(frame, frame_metadata=None, size_nm=5.0):
       """Return the frame median-filtered over a window ``size_nm`` nm wide."""
       size_px = max(1, round(size_nm / frame_metadata["frame_pixel_size_nm"]))
       return median_filter(frame, size=size_px)

It can be registered as a plugin, or tried first as a custom step with
``pipeline.add_filter("median_nm", fn=median_nm, size_nm=4.0)``. The built-in
filters ``gaussian_nm`` (reading the pixel sizes) and ``no_data_to_nan`` (reading
``no_data_value``) work the same way.

Tips & Troubleshooting
----------------------

- If a ``raw`` snapshot is missing, check if it was loaded from an existing bundle;
  OME-TIFF bundles do not keep it (see `Running a pipeline again`_).
- If a plugin does not appear in the CLI, verify that its entry point group is
  ``playnano.filters`` (2D frame operations) or ``playnano.video_processing``
  (3D stack operations).
- For large datasets, prefer exporting HDF5 bundles instead of large JSON logs.

See also
^^^^^^^^

- :doc:`processing-operations-reference` — list of all built-in operations
- :doc:`cli` — command-line usage
- :doc:`gui` — interactive GUI overview
- :doc:`exporting` — export formats and options
- :doc:`analysis` — analysis pipelines and provenance
