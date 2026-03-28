# Installation & Quickstart

This page provides a clean, practical introduction to working with the **inverse-source-em** project.  
It focuses on how to install the package and run the available pipelines using the provided **scripts**, **evaluation suites**, and **notebooks**, without requiring knowledge of the internal Python modules.

The project supports five major workflows:

1. **Surrogate Models**  
   - Dataset generation  
   - Training  
   - Evaluation  
   - Physics vs Surrogate benchmark notebook  

2. **Classification (1–5 sources)**  
   - Dataset generation  
   - Training  
   - Evaluation  
   - Classification evaluation notebook  

3. **Regression (1 source)**  
   - Dataset generation  
   - Training  
   - Evaluation  
   - Regression 1‑source evaluation notebook  

4. **Regression (2 sources)**  
   - Dataset generation  
   - Training  
   - Evaluation  
   - Regression 2‑source evaluation notebook  

5. **Regression (3 sources)**  
   - Dataset generation  
   - Training  
   - Evaluation  
   - Regression 3‑source evaluation notebook  

All workflows rely on the same directory structure:

- `scripts/` — dataset generation and training scripts  
- `evaluation/` — evaluation suites for each pipeline  
- `notebooks/` — Jupyter notebooks for visual analysis  
- `data/` — generated datasets  
- `models/` — pretrained and trained models  

The sections below first show how to **install** the project, and then how to run each workflow using the provided scripts.

## Installation

You can install **inverse-source-em** either directly from GitHub or in editable (development) mode.  
Both methods assume a standard Python environment with **Python 3.10+** and **PyTorch** installed.

### Option A — Install directly from GitHub

```bash
pip install git+https://github.com/th0ma/inverse-source-em.git
```

This installs the package and makes all scripts, evaluation suites, and notebooks usable immediately.

### Option B — Local installation (editable mode)

```bash
git clone https://github.com/th0ma/inverse-source-em.git
cd inverse-source-em
pip install -e .
```

Editable mode is recommended if you plan to run or modify the scripts inside:

- `scripts/`  
- `evaluation/`  
- `notebooks/`  

### Requirements

- **Python 3.10+**  
- **PyTorch** (CPU or GPU version)  
- **NumPy**, **SciPy**, **Matplotlib**, **scikit-learn** (installed automatically)

After installation, all workflows (surrogate, classification, regression) can be executed directly from the project root using the provided scripts.



## Surrogate Dataset Generation

The surrogate workflow begins by generating two datasets, **Esurf** and **Hsurf**, using the built‑in physics solver and the surrogate data generator.  
These datasets are required for training and evaluating the surrogate models.

### Generate the default surrogate datasets

```bash
python scripts/make_surrogate_dataset.py
```

This command produces:

- `data/surrogate/Esurf.npz`
- `data/surrogate/Hsurf.npz`

Each `.npz` file contains:

- `X`: array of shape `(N*M, 5)`  
- `Y`: array of shape `(N*M, 2)`

### Custom dataset size

```bash
python scripts/make_surrogate_dataset.py -s 20000 -a 128
```

Options:

- `--sources` (`-s`): number of sampled sources  
- `--angles` (`-a`): number of observation angles  

### Notes

- The script must be executed from the **project root**.  
- The generated datasets are automatically validated (shapes, dtypes, min/max).  
- The output is stored under `data/surrogate/`, which is used by training, evaluation, and the physics‑vs‑surrogate notebook.

---

## Training Surrogate Models

Once the surrogate datasets (`Esurf.npz`, `Hsurf.npz`) have been generated, you can train the corresponding surrogate models using:

```bash
python scripts/train_surrogate_models.py
```

This script trains two independent models:

- `models/surrogate_Esurf.pth`
- `models/surrogate_Hsurf.pth`

The training pipeline:

1. Loads the surrogate datasets from `data/surrogate/`
2. Builds two `SurrogateMLP` networks (one for Esurf, one for Hsurf)
3. Trains each model with fixed hyperparameters (max_epochs=200, patience=20)
4. Saves the trained weights into the `models/` directory

The script automatically selects CPU or GPU depending on availability and requires no arguments.

---

## Surrogate Evaluation Suite

After training, you can run the full surrogate evaluation suite to verify:

- API consistency  
- broadcasting behavior  
- periodicity  
- rotational symmetry  
- Maxwell boundary consistency  
- numerical accuracy (error maps, interpolation tests)  
- spectral fidelity  
- runtime performance  

Run all evaluation modules with:

```bash
python -m evaluation.surrogates.run_all
```

Each module returns a standardized dictionary:

```
{
    "module": "<name>",
    "status": "passed" | "failed",
    "metrics": {...}
}
```

The unified runner aggregates all results into:

```
{
    "overall_status": "passed" | "failed",
    "results": {
        "api_tests": {...},
        "broadcasting": {...},
        "periodicity": {...},
        "rotation": {...},
        "maxwell": {...},
        "error_maps": {...},
        "interpolation": {...},
        "spectral": {...},
        "timing": {...}
    }
}
```

This ensures that the surrogate models behave consistently with the analytical solver across all physical, numerical, and performance dimensions.


