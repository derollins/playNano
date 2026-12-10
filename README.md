<!-- markdownlint-disable MD033 -->
# ▶️ playNano

<!-- markdownlint-disable MD013 -->
<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/derollins/playNano/main/docs/_static/logo/playnano_logo_dark.svg" />
    <img src="https://raw.githubusercontent.com/derollins/playNano/main/docs/_static/logo/playnano_logo_light.svg" alt="playNano logo" width="420" />
  </picture>
</div>
<!-- markdownlint-enable MD013 -->

## Reproducible processing and analysis of high-speed AFM videos and time-series

<div align="center">

[![GitHub release](https://img.shields.io/github/v/release/derollins/playNano?color=green)](https://github.com/derollins/playNano/releases)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24354757.svg)](https://doi.org/10.5281/zenodo.24354757)
[![PyPI version](https://img.shields.io/pypi/v/playNano?color=blue)](https://pypi.org/project/playNano/)
[![PyPI downloads](https://img.shields.io/pypi/dm/playNano?color=blue)](https://pypi.org/project/playNano/)
[![Documentation](https://img.shields.io/badge/docs-GitHub%20Pages-blue?logo=github)](https://derollins.github.io/playNano/main/)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/playNano)
[![License](https://img.shields.io/badge/license-GPLv3-blue)](COPYING)
![CI](https://github.com/derollins/playNano/actions/workflows/pre-commit.yaml/badge.svg)
[![Tests](https://github.com/derollins/playNano/actions/workflows/test.yaml/badge.svg)](https://github.com/derollins/playNano/actions/workflows/test.yaml)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Code style: flake8](https://img.shields.io/badge/code%20style-flake8-456789.svg)](https://github.com/psf/flake8)
[![codecov](https://codecov.io/github/derollins/playNano/graph/badge.svg?token=NEV1OC12AV)](https://codecov.io/github/derollins/playNano)

</div>

**playNano** is a Python toolkit for loading, processing, analysing and exporting time-series AFM data,
such as high-speed AFM (HS-AFM) videos. It supports interactive playback, flexible processing pipelines,
and provenance-aware analysis tracking, and export in multiple formats, including OME-TIFF, NPZ (NumPy zipped archive),
HDF5 bundles, and animated videos and GIFs.

The **playNano** package handles complete time-series datasets—such as high-speed AFM videos—as unified, time-aware
stacks rather than separate frames. Every step in a processing or analysis pipeline is recorded for full reproducibility
and provenance tracking.

Learn more about the motivation, design, and structure of playNano in the [Introduction](https://derollins.github.io/playNano/main/introduction.html).

Use it from Python, the command line or an interactive viewer: see [Quickstart](#-quickstart).

This project is in development. If you find any issues, please open an issue at:
<https://github.com/derollins/playNano/issues>

Questions? Email: <d.e.rollins@leeds.ac.uk>

## 📘 Documentation

Full documentation: <https://derollins.github.io/playNano/main/>

📜 [Changelog](https://derollins.github.io/playNano/main/changelog.html)

---

## ✨ Features

- 📂 **Reads HS-AFM videos** — `.h5-jpk`, `.asd` and `.aris` files, and folders of `.jpk` or `.spm` frames.
- ▶️ **Interactive video viewer** — PySide6-based GUI with playback, z-scale control, and export tools.
- 🪟 **Processing pipeline** — applies filters and masks with full provenance tracking.
- 📏 **Analysis pipeline** — runs detection, clustering, and tracking with reproducible outputs.
- 📩 **Flexible exports** — save data to OME-TIFF, NPZ, HDF5, and annotated videos as GIF, MP4, AVI or a folder
  of PNG files.
- 🎨 **Optimised colormaps** — new colourmaps with steadily increasing lightness for clear, artefact-free images, alongside
  traditional AFM colour maps and `matplotlib` defaults.
- 🔌 **Extensible design** — add your own filters or analysis modules as plugins.

---

## 📦 Installation

playNano needs Python 3.10–3.13 and is installed from PyPI, with the GUI:

```bash
python -m pip install "playnano[gui]"
```

Keep the quotes: without them, zsh (the macOS default shell) rejects the square brackets.

**Without the GUI** (for scripts, servers, clusters and AI agents): `python -m pip install playnano` installs
everything except `playnano play`, without Qt. Use this when playNano is a dependency of another package.

Installing it in a virtual environment is recommended. New to Python? The
[installation guide](https://derollins.github.io/playNano/main/installation.html) is written for beginners:
it shows how to create a virtual environment (with conda or venv) and install playNano step by step. For a
development setup, see [CONTRIBUTING.md](CONTRIBUTING.md).

## 🚀 Quickstart

**Play a file (GUI):**

<!-- markdownlint-disable MD013 -->
<p align="center">
  <img src="https://github.com/derollins/playNano/raw/main/docs/images/GUI_window.png" alt="playNano GUI main window" width="400" />
</p>
<!-- markdownlint-enable MD013 -->

```bash
playnano play ./tests/resources/sample_0.h5-jpk # This command opens example data if run in the project root
```

Replace the path with the location of your data (file for asd/h5-jpk/aris or folder for spm/jpk).
This opens an interactive window that can be used to view the videos and configure formatting, annotations and
colormaps, for the display and animated exports.

Press the **f** key or press **Apply Filters** to level the data with default steps.

**Batch process + make GIF** (the same levelling as the Python example below):

<!-- markdownlint-disable MD013 -->
```bash
playnano process ./tests/resources/sample_0.h5-jpk \
  --processing "row_median_align;remove_plane;mask_threshold:threshold=0.5;row_median_align;polynomial_flatten:order=2;clear;gaussian_filter:sigma=1.0" \
  --export tif,npz --make-gif --draw-ts --output-folder ./results
```
<!-- markdownlint-enable MD013 -->

**Load and analyse a video in Python:**

```python
from playnano.afm_stack import AFMImageStack
from playnano.analysis.pipeline import AnalysisPipeline
from playnano.processing.pipeline import ProcessingPipeline

# Channel names by format: "height_trace" (JPK), "TP" (.asd), "HeightTrace" (.aris), "Height Sensor" (.spm)
stack = AFMImageStack.load_data("tests/resources/sample_0.h5-jpk", channel="height_trace")

# Level: align rows, remove the tilt, mask features, level again without them, smooth.
(
    ProcessingPipeline(stack)
    .add_filter("row_median_align")
    .add_filter("remove_plane")
    .add_mask("mask_threshold", threshold=0.5)  # height in nm
    .add_filter("row_median_align")  # masked: features are left out of the row medians
    .add_filter("polynomial_flatten", order=2)
    .clear_mask()
    .add_filter("gaussian_filter", sigma=1.0)
    .run()
)

# Detect features in each frame and link them into tracks.
analysis = AnalysisPipeline()
analysis.add(  # mask_morphological closes small gaps, so each particle is one feature
    "feature_detection", mask_fn="mask_morphological", threshold=0.5, structure_size=9, min_size=30
)
analysis.add("particle_tracking", max_distance=5.0)  # pixels
record = analysis.run(stack, log_to="results/analysis.json")
print(record["analysis"]["step_2_particle_tracking"]["n_tracks"], "tracks")
```

Every processing step is recorded in `stack.provenance`, and `results/analysis.json` records the analysis steps,
their parameters and versions, and the results.

See the full docs for the complete [CLI reference](https://derollins.github.io/playNano/main/cli.html),
[GUI guide](https://derollins.github.io/playNano/main/gui.html), filters, YAML schemas, and examples.

## 🎨 Optimised Colormaps

playNano adds `afm_brown` (the default), a perceptually uniform AFM colormap that avoids the dark plateau and flicker
of traditional AFM colour maps; `playnano_gold`, a high-contrast map optomised for HS-AFM whose lightness rises steadily
from black to white; and `classic_afm` which replicates traditional AFM colormaps for continuity.
All are registered as `matplotlib` colormaps on import. See [Colormaps](https://derollins.github.io/playNano/main/colormaps.html)
for why they were designed and how they compare.

<!-- markdownlint-disable MD013 -->
<p align="center">
  <img src="https://raw.githubusercontent.com/derollins/playNano/main/docs/images/native_colormaps.png" alt="playNano native colormaps" width="400" />
</p>
<!-- markdownlint-enable MD013 -->

## 📒 Notebooks

<!-- markdownlint-disable MD013 -->
<p align="center">
  <img src="https://github.com/derollins/playNano/raw/main/docs/images/notebook_capture.png" alt="playNano demonstration notebook" width="400" />
</p>
<!-- markdownlint-enable MD013 -->

To access and use the [Notebooks](https://derollins.github.io/playNano/main/notebooks.html) you need to clone the
repository and install the required dependencies `pip install -e .[notebooks]` see the docs page for more
details and full instructions: <https://derollins.github.io/playNano/main/notebooks.html>

Once installed use `jupyter notebook` to open jupyter notebook and navigate to the notebooks/ folder. These
notebooks allow the user to experiment with using **playNano** programmatically and allows the user to test
pipelines interactively and with rapid feedback on the parameters that may need adjusting in order to process
a high-speed dataset.

## 🔌 Available Plugins

Installed in the same environment as playNano, these packages add processing steps (and analysis modules) that
appear alongside the built-in ones:

- **[pnanolocz](https://github.com/derollins/Python-Nanolocz-Library)** (`pip install pnanolocz`): the NanoLocz
  levelling and automatic levelling routines in Python (`pnanolocz_level`, `pnanolocz_level_auto`).
- **[afmlevel](https://github.com/mayatek1/afMLevel)** (`pip install afmlevel`): machine-learning AFM levelling
  (`level_ml_bg`, `level_ml_mask`, `level_ml_bg_single`).
- **[playNano-plugins](https://github.com/derollins/playNano-plugins)**
  (`pip install git+https://github.com/derollins/playNano-plugins`): extra filters and analysis modules, such as
  `topostats_filter` and `particle_boundary_size`.

To write your own, see [Plugins](https://derollins.github.io/playNano/main/processing.html#plugins).

## 🤝 Contributing

Contributions are welcome — bug reports, new features, processing plugins, and analysis modules.
See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, code style requirements, and guidance
on how to contribute analysis modules and processing plugins either directly or via the
[playNano-plugins](https://github.com/derollins/playNano-plugins) repository.

## 🔗 Related Software

playNano builds on and was inspired by [AFMReader](https://github.com/AFM-SPM/AFMReader) (used to read `.asd`,
`.jpk` and `.spm` files) [NanoLocz](https://github.com/George-R-Heath/NanoLocz) and [TopoStats](https://github.com/AFM-SPM/TopoStats).
See [Related software](https://derollins.github.io/playNano/main/related-software.html) for what each one does.

## 📜 License

This project is licensed under the [GNU General Public License v3.0 (GPLv3)](https://www.gnu.org/licenses/gpl-3.0.html)

## 📖 Citing playNano

If you use **playNano** in academic work, please cite it using its Zenodo DOI:

> Rollins, D. E. (2026). *playNano: Reproducible Processing and Analysis of High-Speed AFM Videos*
> [Computer software]. Zenodo. <https://doi.org/10.5281/zenodo.24354757>

This DOI always resolves to the latest release. For reproducibility, cite the version you used: each release has its
own DOI, listed on the [Zenodo page](https://doi.org/10.5281/zenodo.24354757), and `playnano --version` shows which
version is installed. The citation details are also in [CITATION.cff](CITATION.cff), which GitHub's "Cite this
repository" button uses.

<details>
<summary>Show BibTeX</summary>

```bibtex
@software{rollins2026playnano,
  author    = {Rollins, Daniel E.},
  title     = {playNano: Reproducible Processing and Analysis of High-Speed AFM Videos},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24354757},
  url       = {https://doi.org/10.5281/zenodo.24354757}
}
```

</details>

## AI Transparency Note

AI-based tools were used for limited typing/formatting assistance
and for debugging, refactoring, and documentation suggestions. All code paths,
algorithms, and final behaviour were reviewed and validated by the author.

## Included Fonts

playNano bundles **Steps Mono** by [Velvetyne Type Foundry](https://velvetyne.fr/fonts/steps-mono/) and **Basic** by
[Eben Sorkin](https://github.com/EbenSorkin), both under the SIL Open Font License 1.1; the licence texts are in
`src/playnano/resources/fonts/`.
