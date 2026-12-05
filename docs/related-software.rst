Related Software
================

.. meta::
   :description: Software related to playNano for AFM and high-speed AFM data: TopoStats,
      AFMReader, NanoLocz, and packages that add steps to playNano as plugins.

These software packages have helped and inspired **playNano**.

TopoStats
---------

`TopoStats <https://github.com/AFM-SPM/TopoStats>`_ is a general AFM image processing
programme written in Python that batch processes AFM images. TopoStats is able to flatten
raw AFM images, mask objects and provides advanced analysis tools including U-net based
masking.

AFMReader
---------

Spun out of TopoStats, `AFMReader <https://github.com/AFM-SPM/AFMReader>`_ is a Python
library for loading a variety of AFM file formats. It returns each image as a NumPy array
with the planar pixel-to-nanometre conversion factor. Within playNano this library is used
to open ``.asd`` files and the folder-based AFM video formats (``.jpk``, ``.spm``).

NanoLocz
--------

`NanoLocz <https://github.com/George-R-Heath/NanoLocz>`_ is a free MATLAB app with an
interactive GUI that is able to load, process and analyse AFM images and high-speed AFM
videos. Featuring mask analysis, particle detection and tracking, it also integrates
Localization AFM (`L-AFM <https://www.nature.com/articles/s41586-021-03551-x>`_).

Its masking, levelling and automatic levelling routines have been rewritten in Python as
`Python-NanoLocz-Library <https://github.com/derollins/Python-Nanolocz-Library>`_
(``pnanolocz``), which can be used directly in playNano as a plugin (see below).

Packages that work as playNano plugins
--------------------------------------

Installed in the same environment as playNano, these packages add steps that appear
alongside the built-in ones (see :ref:`plugins` to write your own):

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Package
     - Install
     - Adds
   * - `pnanolocz <https://github.com/derollins/Python-Nanolocz-Library>`_
     - ``pip install pnanolocz``
     - NanoLocz levelling: filters ``pnanolocz_level`` and ``pnanolocz_level_auto``.
   * - `afmlevel <https://github.com/mayatek1/afMLevel>`_
     - ``pip install afmlevel``
     - Machine-learning levelling: video processing steps ``level_ml_bg`` and
       ``level_ml_mask``, and the per-frame filter ``level_ml_bg_single``.
   * - `playNano-plugins <https://github.com/derollins/playNano-plugins>`_
     - ``pip install git+https://github.com/derollins/playNano-plugins``
       (not on PyPI)
     - Extra filters and analysis modules, for example the filter ``topostats_filter``
       and the analysis module ``particle_boundary_size``.
