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


## Classification (1–5 Sources)

The classification module addresses a fundamental inverse problem:  
**given boundary field measurements, determine how many sources are active inside the domain.**

Unlike the surrogate models — which approximate the forward map  
$(\rho_s, \phi_s, \theta) \mapsto (E_{\text{surf}}, H_{\text{surf}})$ —  
the classification pipeline learns a *discrete* mapping:

$$
(E_{\mathrm{surf}}(\theta),\; H_{\mathrm{surf}}(\theta))
\longrightarrow
S \in \{1,2,3,4,5\}
$$


To achieve this efficiently, the classifier is trained on synthetic data generated by the surrogate forward model.  
This enables large‑scale dataset creation and fast experimentation without repeatedly calling the analytical solver.

The classification workflow consists of three steps:

1. **Dataset Generation**  
   Create multi‑source field measurements for classes $S = 1..5$, using the surrogate forward model.

2. **Training the Classifier**  
   Train a neural network to predict the number of sources from the boundary fields.

3. **Evaluation**  
   Validate accuracy on held‑out test data and inspect confusion matrices.

The following sections describe each step in detail.

## Classification Dataset Generation

To train a classifier that predicts the number of active sources  
$S \in \{ 1, 2, 3, 4, 5 \} $ from boundary field measurements, we first need to
generate a labeled dataset.  
This dataset is created synthetically using the surrogate forward model, which
allows fast sampling of multi‑source configurations.

The dataset contains both $E_{\text{surf}}(\theta)$ and $H_{\text{surf}}(\theta)$,
split into train/validation/test sets and stored as a single `.npz` file.

### Generate the default classification dataset

```bash
python scripts/make_classification_dataset.py
```

This produces a directory:

```
data/classification/
    classification_dataset.npz
```

with the following arrays:

- `X_train`, `X_val`, `X_test`  
  shape: `(N, 4, num_angles)`  
  where the 4 channels correspond to  
  `[Re(E), Im(E), Re(H), Im(H)]`.

- `y_train`, `y_val`, `y_test`  
  integer labels in `{1, 2, 3, 4, 5}`.

### Custom dataset size

You can control the number of observation angles and the number of samples per class:

```bash
python scripts/make_classification_dataset.py -a 64 -c 8000 8000 8000 16000 16000
```

Options:

- `--angles` (`-a`): number of observation angles  
- `--counts` (`-c`): five integers specifying samples per class $S=1..5$  
- `--out` (`-o`): output directory (default: `data/classification/`)

### Notes

- The surrogate forward model (`SurrogateEM` + `SurrogateWrapper`) is used for fast dataset generation.  
- The analytical solver (`PhysicsTM`) is instantiated only to obtain the domain radius $R$.  
- The dataset is automatically validated (shapes, dtypes, NaN/Inf checks).  
- The script must be executed from the **project root**.

This dataset is then used to train the classification model described in the next section.


## Training the Classification Model

Once the classification dataset has been generated, you can train a neural
network to predict the number of active sources  
$S \in \{ 1, 2, 3, 4, 5 \} $ from boundary field measurements.

Training is performed using the built‑in `ResNet1D` classifier, which operates
on the 4‑channel input:

- $\mathrm{Re}(E_{\text{surf}})$  
- $\mathrm{Im}(E_{\text{surf}})$  
- $\mathrm{Re}(H_{\text{surf}})$  
- $\mathrm{Im}(H_{\text{surf}})$  

### Train the classifier

```bash
python scripts/train_classification_model.py
```

This script:

1. Loads `classification_dataset.npz` from `data/classification/`
2. Builds PyTorch `DataLoader` objects for train/val/test
3. Instantiates a `ResNet1D` classifier with fixed hyperparameters
4. Trains the model with validation monitoring and early stopping
5. Saves the best checkpoint to:

```
models/classifier_1_to_5_resnet1d.pth
```

### Notes

- Training automatically uses GPU if available.  
- The dataset must be generated before running this script.  
- The classifier predicts a single integer label in `{1,2,3,4,5}`.  
- The training loop includes accuracy tracking and validation‑based checkpointing.

The next section covers evaluation and usage of the trained classifier.


## Classification Evaluation

After training the classifier, you can evaluate its predictive performance on
the held‑out test set using the built‑in accuracy module.

The evaluation computes:

- **overall accuracy**  
- **per‑class accuracy**  
- **macro accuracy** (mean over classes)  
- **weighted accuracy** (weighted by class frequency)

### Run accuracy evaluation

```python
from inverse_source_em.evaluation.classification_accuracy import evaluate
import numpy as np
import torch

# Load dataset
data = np.load("data/classification/classification_dataset.npz")
X_test = data["X_test"]
y_test = data["y_test"]

# Load trained model
model = torch.load("models/classifier_1_to_5_resnet1d.pth", map_location="cpu")

# Evaluate
out = evaluate(model, X_test, y_test, device="cpu")
print(out)
```

The returned dictionary has the form:

```
{
    "module": "accuracy",
    "status": "passed",
    "metrics": {
        "accuracy": 0.xxx,
        "per_class": [...],
        "macro_accuracy": ...,
        "weighted_accuracy": ...
    }
}
```

This provides a complete summary of the classifier’s performance across all
five source-count classes.


## Confusion Matrix Evaluation

Beyond accuracy, it is often useful to inspect how the classifier behaves on
each individual class. The confusion‑matrix evaluation module provides a
detailed breakdown of class‑wise performance.

It computes:

- **raw confusion matrix**  
- **normalized confusion matrix** (each row sums to 1)  
- **precision**, **recall**, and **F1 score** per class  

### Run confusion‑matrix evaluation

```python
from inverse_source_em.evaluation.classification_confusion import evaluate
import numpy as np
import torch

# Load dataset
data = np.load("data/classification/classification_dataset.npz")
X_test = data["X_test"]
y_test = data["y_test"]

# Load trained model
model = torch.load("models/classifier_1_to_5_resnet1d.pth", map_location="cpu")

# Evaluate
out = evaluate(model, X_test, y_test, device="cpu")
print(out)
```

The returned dictionary has the form:

```
{
    "module": "confusion",
    "status": "passed",
    "metrics": {
        "confusion_raw": [...],
        "confusion_norm": [...],
        "precision": [...],
        "recall": [...],
        "f1": [...]
    }
}
```

This evaluation helps identify which source‑count classes are most easily
confused and provides a deeper understanding of model performance.


## Noise Robustness Evaluation

To assess how well the classifier tolerates measurement noise, the noise‑robustness
module evaluates performance under additive Gaussian noise of increasing strength.

Noise is scaled relative to the global standard deviation of the training set,
ensuring consistent perturbation across datasets.

The evaluation computes:

- **accuracy vs. noise level**  
- **per‑class accuracy vs. noise level**  
- **robustness slope** (linear degradation rate)

### Run noise‑robustness evaluation

```python
from inverse_source_em.evaluation.classification_noise import evaluate
import numpy as np
import torch

# Load dataset
data = np.load("data/classification/classification_dataset.npz")
X_train = data["X_train"]
X_test  = data["X_test"]
y_test  = data["y_test"]

# Load trained model
model = torch.load("models/classifier_1_to_5_resnet1d.pth", map_location="cpu")

# Evaluate
out = evaluate(model, X_test, y_test, X_train, device="cpu")
print(out)
```

The returned dictionary has the form:

```
{
    "module": "noise_robustness",
    "status": "passed",
    "metrics": {
        "noise_levels": [...],
        "accuracy": [...],
        "per_class_accuracy": [...],
        "robustness_slope": ...
    }
}
```

This evaluation quantifies how quickly performance degrades as noise increases,
providing a practical measure of classifier stability.


## Timing Evaluation

To measure the inference speed of the classifier, the timing module evaluates
how long it takes to process samples under different batch sizes. This provides
a practical estimate of runtime performance and scalability.

The evaluation computes:

- **time per sample** (in milliseconds)  
- **throughput** (samples per second)  
- **batch‑size scaling** for batch sizes 1, 8, 32, 128  

### Run timing evaluation

```python
from inverse_source_em.evaluation.classification_timing import evaluate
import numpy as np
import torch

# Load dataset
data = np.load("data/classification/classification_dataset.npz")
X_test = data["X_test"]
y_test = data["y_test"]

# Load trained model
model = torch.load("models/classifier_1_to_5_resnet1d.pth", map_location="cpu")

# Evaluate
out = evaluate(model, X_test, y_test, device="cpu")
print(out)
```

The returned dictionary has the form:

```
{
    "module": "timing",
    "status": "passed",
    "metrics": {
        "time_per_sample_ms": ...,
        "throughput_samples_per_sec": ...,
        "batch_scaling": {
            1: ...,
            8: ...,
            32: ...,
            128: ...
        }
    }
}
```

This evaluation quantifies the runtime efficiency of the classifier and how it
scales with batch size.


## Run All Classification Evaluations

To run the full evaluation suite in a single command, use the unified
classification evaluator. This script loads the trained classifier and the
classification dataset, then executes:

- accuracy evaluation  
- confusion‑matrix evaluation  
- noise‑robustness evaluation  
- timing evaluation  

### Run the full evaluation suite

```bash
python -m inverse_source_em.evaluation.classification.run_all
```

This produces a summary such as:

```
=== Classification Evaluation Summary ===

Overall status: passed

[accuracy] status: passed
[confusion] status: passed
[noise_robustness] status: passed
[timing] status: passed
```

### Returned structure

The Python API returns a dictionary:

```
{
    "overall_status": "passed",
    "results": {
        "accuracy": {...},
        "confusion": {...},
        "noise_robustness": {...},
        "timing": {...}
    }
}
```

This provides a complete, standardized evaluation of the classifier across
performance, robustness, and runtime dimensions.


