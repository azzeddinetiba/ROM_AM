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

**Python versions:** >=3.8. Tested on 3.14 (standard and free-threaded).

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

## Renamed surrogates

The surrogates written for fluid-structure interaction now have general names:

| Old class | New class |
|---|---|
| `rom_am.fluid_surrogate.FluidSurrog` | `rom_am.dyn_surrogate.DynSurrogate` |
| `rom_am.tracked_fluid_surrogate.TrackedFluidSurrog` | `rom_am.tracked_param_dyn_surrogate.TrackedParamDynSurrogate` |
| `rom_am.solid_rom.solid_ROM` | `rom_am.static_surrogate.StaticSurrogate` |

The old classes still work with their old names, and issue a `FutureWarning`. **They will be removed after December 2027.** The new classes only accept the new names.

In `DynSurrogate` and `TrackedParamDynSurrogate`:

| | Old names | New names |
|---|---|---|
| `train` | `dispData`, `fluidPrevData`, `fluidData` | `controlData`, `prevStateData`, `stateData` |
| `train` | `rank_pres`, `rank_disp` | `rank_state`, `rank_control` |
| `train` | `precomputedReducLoad` | `precomputedReducState` |
| `augmentData` | `newdispData`, `newfluidPrevData`, `newfluidData` | `newControlData`, `newPrevStateData`, `newStateData` |
| `predict` | `newDisp`, `newPrevLoad` | `newControl`, `newPrevState` |
| `predict` | `takes_low_dimensional_disp` | `takes_low_dimensional_control` |
| all three | `solidReduc` | `controlReduc` |
| attributes | `reducLoad`, `reducLoadLocals`, `reducDisp` | `reducState`, `reducStateLocals`, `reducControl` |
| attributes | `reducedLoadData`, `reducedPrevLoadData`, `reducedDispData` | `reducedStateData`, `reducedPrevStateData`, `reducedControlData` |

In `StaticSurrogate`:

| | Old names | New names |
|---|---|---|
| `train` | `pres_data`, `disp_data`, `previous_disp_data` | `input_data`, `output_data`, `previous_output_data` |
| `train` | `rank_pres`, `rank_disp` | `rank_input`, `rank_output` |
| `train` | `forcesReduc_model`, `dispReduc_model` | `inputReduc_model`, `outputReduc_model` |
| `train` | `trained_forcesReduc`, `trained_dispReduc` | `trained_inputReduc`, `trained_outputReduc` |
| methods | `pred(new_pres, previous_disp)` | `predict(new_input, previous_output)` |
| methods | `reduce_load(new_load)` | `reduce_input(new_input)` |
| methods | `return_big_disps`, `return_big_strains` | `return_big_outputs`, `predict_stored_inputs` |
| attributes | `forcesReduc`, `dispReduc_model` | `inputReduc`, `outputReduc_model` |
| attributes | `stored_load_coeffs`, `stored_disp_coeffs`, `current_disp_coeff` | `stored_input_coeffs`, `stored_output_coeffs`, `current_output_coeff` |
| attributes | `predLoadCoeffs`, `predDispCoeffs` | `predInputCoeffs`, `predOutputCoeffs` |
| attributes | `pres_coeff_*`, `disp_coeff_*` | `input_coeff_*`, `output_coeff_*` |

The order of the arguments did not change.

**Saved models:** the pickles of the old classes will stop loading when these are removed. To keep one, load it, give it its new class, and save it again:

```python
import pickle
from rom_am.dyn_surrogate import DynSurrogate

with open("model.pkl", "rb") as f:
    model = pickle.load(f)
model.__class__ = DynSurrogate
model.save("model_v0.4.0")
```
