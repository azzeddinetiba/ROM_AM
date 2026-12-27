# ROM_AM

![example workflow](https://github.com/azzeddinetiba/ROM_AM/actions/workflows/python-app.yml/badge.svg) <!-- Python versions supported -->
![Python Versions](https://img.shields.io/badge/python-%3E%3D3.8-blue)

<!-- Last commit -->
![Last Commit](https://img.shields.io/github/last-commit/azzeddinetiba/ROM_AM) <!-- Open issues -->
![Issues](https://img.shields.io/github/issues/azzeddinetiba/ROM_AM)

<!-- Stars -->
![Stars](https://img.shields.io/github/stars/azzeddinetiba/ROM_AM?style=social)

<!-- License -->
![License](https://img.shields.io/github/license/azzeddinetiba/ROM_AM) <!-- DOI (if published on Zenodo) -->
[![DOI](https://zenodo.org/badge/DOI/10.1016/j.cpc.2025.109522.svg)](https://doi.org/10.1016/j.cpc.2025.109522)

<p align="center">
<img src="./References/rom_am-logo.svg" alt="Alt Text" width="300" height="200">
</p>


-------------------------------------------------------------------------------------

## Installation

### Quick Install

```bash
pip install .
```

**Tested on:** Windows, Ubuntu and macOS with arm64 and x64 architectures.

**Python versions:** >=3.8. Tested on 3.10 and free-threaded 3.15.3 (not yet on Github CI).

### Example Data Files (Optional)

This repository keeps the example notebooks in git, while large data files are hosted separately on **Zenodo**.

If you only want the code and notebooks, a filtered clone is recommended:

```bash
git clone --filter=blob:none --single-branch https://github.com/azzeddinetiba/ROM_AM.git
```

You can also use a shallow clone if you only need the latest state:

```bash
git clone --depth 1 https://github.com/azzeddinetiba/ROM_AM.git
```

**Notes:**

- Jupyter notebooks (`.ipynb`) are kept in this repository
- Large datasets are intended to be downloaded separately from Zenodo (coming soon)
- If you only want to browse or read the notebooks, no dataset download is needed

![](References/Piezo/fom_dmd_veloc_x.gif)

![](References/Piezo/fom_dmd_accel.gif)
