Quickstart
==========

This short quickstart gets **playNano** running quickly (recommended: **conda**) using
the CLI and GUI. For full details see the linked pages (:doc:`installation`, :doc:`cli`,
:doc:`gui`, :doc:`processing`, :doc:`analysis`).

1. Create a conda environment (recommended)
-------------------------------------------

Ensure you have Anaconda or Miniconda installed (see :doc:`installation` for links) and
open the terminal (Anaconda PowerShell Prompt for Windows).

.. code-block:: bash

   conda create -n playnano_env python=3.11
   conda activate playnano_env

2. Install playNano from PyPI
-----------------------------

Install the latest release of **playNano** from PyPI using pip.

.. code-block:: bash

   python -m pip install "playnano[gui]"

Keep the quotes. Leave out ``[gui]`` to install without the GUI (``playnano play``), for example on a
cluster; see :doc:`installation`.

3. Quick verification
---------------------

.. code-block:: bash

   playnano --help
   python -c "import playnano; print(playnano.__version__)"

4. Most common actions (one-liners)
-----------------------------------

Launch interactive GUI:
^^^^^^^^^^^^^^^^^^^^^^^

To open a sample file in the GUI, run:

.. code-block:: bash

   playnano play ./tests/resources/sample_0.h5-jpk  # Opens GUI with loaded file

This opens a sample AFM file when run in the project root. Change the path to your
own data to view other files. A preset processing pipeline can be
applied by pressing the "F" key or the "Apply Filters" button in the GUI. You can
find out more about using the GUI in :doc:`gui`.

Batch process, analysis and export (no GUI):
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For batch processing and analysis the processing and analysis pipelines are run through separate commands.
To run these commands on example data, these commands can be run from the project root.

.. code-block:: bash

   playnano process ./tests/resources/sample_0.h5-jpk \
     --processing "remove_plane;mask_mean_offset:factor=1;row_median_align;polynomial_flatten:order=2" \
     --export h5,tif,npz --make-gif --draw-ts --output-folder ./results --output-name sample_processed

This will load demo data, apply a processing pipeline, export the processed data as an HDF5 file (``h5``), a
NumPy zipped archive (``npz``) and a multi-page OME-TIFF (``tif``) to the ``./results`` folder. It will also
generate an animated GIF (from ``--make-gif``) with scale bar and frame timestamp annotations.

.. note::
   ``_filtered`` is automatically appended to the output name when processing is applied.

Run analysis (detection + tracking):

.. code-block:: bash

   playnano analyze ./results/sample_processed_filtered.h5 \
     --analysis-steps "feature_detection:mask_fn=mask_mean_offset,factor=0.5;particle_tracking:max_distance=3"

5. Where to go next
-------------------

- Full installation instructions and platform notes: :doc:`installation`
- CLI reference and flags: :doc:`cli`
- GUI overview and shortcuts: :doc:`gui`
- Processing pipeline details + YAML schema: :doc:`processing`
- Exporting data and GIFs: :doc:`exporting`
- Analysis API and CLI usage: :doc:`analysis`
- Step-by-step Jupyter demo: :doc:`notebooks`
