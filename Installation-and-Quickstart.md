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

## 1. Installation

You can install **inverse-source-em** either directly from GitHub or in editable (development) mode.  
Both methods assume a standard Python environment with **Python 3.10+** and **PyTorch** installed.

**Option A — Install directly from GitHub**

```bash
pip install git+https://github.com/th0ma/inverse-source-em.git
```

This installs the package and makes all scripts, evaluation suites, and notebooks usable immediately.

**Option B — Local installation (editable mode)**

```bash
git clone https://github.com/th0ma/inverse-source-em.git
cd inverse-source-em
pip install -e .
```

Editable mode is recommended if you plan to run or modify the scripts inside:

- `scripts/`  
- `evaluation/`  
- `notebooks/`  

**Requirements**

- **Python 3.10+**  
- **PyTorch** (CPU or GPU version)  
- **NumPy**, **SciPy**, **Matplotlib**, **scikit-learn** (installed automatically)

After installation, all workflows (surrogate, classification, regression) can be executed directly from the project root using the provided scripts.



## 2.1. Surrogate Dataset Generation

The surrogate workflow begins by generating two datasets, **Esurf** and **Hsurf**, using the built‑in physics solver and the surrogate data generator.  
These datasets are required for training and evaluating the surrogate models.

**Generate the default surrogate datasets**

```bash
python scripts/make_surrogate_dataset.py
```

This command produces:

- `data/surrogate/Esurf.npz`
- `data/surrogate/Hsurf.npz`

Each `.npz` file contains:

- `X`: array of shape `(N*M, 5)`  
- `Y`: array of shape `(N*M, 2)`

**Custom dataset size**

```bash
python scripts/make_surrogate_dataset.py -s 20000 -a 128
```

Options:

- `--sources` (`-s`): number of sampled sources  
- `--angles` (`-a`): number of observation angles  

**Notes**

- The script must be executed from the **project root**.  
- The generated datasets are automatically validated (shapes, dtypes, min/max).  
- The output is stored under `data/surrogate/`, which is used by training, evaluation, and the physics‑vs‑surrogate notebook.

---

## 2.2.Training Surrogate Models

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

## 2.3. Surrogate Evaluation Suite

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


## 3. Classification (1–5 Sources)

The classification module addresses a fundamental inverse problem:  
**given boundary field measurements, determine how many sources are active inside the domain.**

Unlike the surrogate models — which approximate the forward map  
$(\rho_s,\\,\phi_s,\\,\theta)\mapsto(E_{\text{surf}},\\,H_{\text{surf}})$ —  
the classification pipeline learns a *discrete* mapping:

$$
(E_{\mathrm{surf}}(\theta),\\,H_{\mathrm{surf}}(\theta))
\longrightarrow
S\in\\{1,2,3,4,5\\}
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

## 3.1. Classification Dataset Generation

To train a classifier that predicts the number of active sources  
$S\in\\{1,2,3,4,5\\}$ from boundary field measurements, we first need to
generate a labeled dataset.  
This dataset is created synthetically using the surrogate forward model, which
allows fast sampling of multi‑source configurations.

The dataset contains both $E_{\text{surf}}(\theta)$ and $H_{\text{surf}}(\theta)$,
split into train/validation/test sets and stored as a single `.npz` file.

**Generate the default classification dataset**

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

**Custom dataset size**

You can control the number of observation angles and the number of samples per class:

```bash
python scripts/make_classification_dataset.py -a 64 -c 8000 8000 8000 16000 16000
```

Options:

- `--angles` (`-a`): number of observation angles  
- `--counts` (`-c`): five integers specifying samples per class $S=1..5$  
- `--out` (`-o`): output directory (default: `data/classification/`)

**Notes**

- The surrogate forward model (`SurrogateEM` + `SurrogateWrapper`) is used for fast dataset generation.  
- The analytical solver (`PhysicsTM`) is instantiated only to obtain the domain radius $R$.  
- The dataset is automatically validated (shapes, dtypes, NaN/Inf checks).  
- The script must be executed from the **project root**.

This dataset is then used to train the classification model described in the next section.


## 3.2. Training the Classification Model

Once the classification dataset has been generated, you can train a neural
network to predict the number of active sources  
$S\in\\{1,2,3,4,5\\}$ from boundary field measurements.

Training is performed using the built‑in `ResNet1D` classifier, which operates
on the 4‑channel input:

- $\mathrm{Re}(E_{\text{surf}})$  
- $\mathrm{Im}(E_{\text{surf}})$  
- $\mathrm{Re}(H_{\text{surf}})$  
- $\mathrm{Im}(H_{\text{surf}})$  

**Train the classifier**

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

**Notes**

- Training automatically uses GPU if available.  
- The dataset must be generated before running this script.  
- The classifier predicts a single integer label in `{1,2,3,4,5}`.  
- The training loop includes accuracy tracking and validation‑based checkpointing.

The next section covers evaluation and usage of the trained classifier.


## 3.3. Classification Evaluation

After training the classifier, you can evaluate its predictive performance on
the held‑out test set using the built‑in accuracy module.

The evaluation computes:

- **overall accuracy**  
- **per‑class accuracy**  
- **macro accuracy** (mean over classes)  
- **weighted accuracy** (weighted by class frequency)

**Run accuracy evaluation**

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


**Confusion Matrix Evaluation**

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


**Noise Robustness Evaluation**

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


**Timing Evaluation**

To measure the inference speed of the classifier, the timing module evaluates
how long it takes to process samples under different batch sizes. This provides
a practical estimate of runtime performance and scalability.

The evaluation computes:

- **time per sample** (in milliseconds)  
- **throughput** (samples per second)  
- **batch‑size scaling** for batch sizes 1, 8, 32, 128  

**Run timing evaluation**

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


**Run All Classification Evaluations**

To run the full evaluation suite in a single command, use the unified
classification evaluator. This script loads the trained classifier and the
classification dataset, then executes:

- accuracy evaluation  
- confusion‑matrix evaluation  
- noise‑robustness evaluation  
- timing evaluation  

**Run the full evaluation suite**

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

**Returned structure**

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


## 4.1. Regression I (Single‑Source Localization) — Dataset Generation

To train a regression model that predicts the location of a single source  
$$\left(\rho_s,\\,\phi_s\right)$$
from boundary field measurements, we first generate a synthetic dataset using
the surrogate forward models for $E_{\text{surf}}$ and $H_{\text{surf}}$.

Run the dataset generator:

```bash
python scripts/make_1src_dataset.py
```

This script:

1. Loads the canonical surrogate models  
2. Generates $N$ single‑source samples using the surrogate forward map  
3. Applies 2‑pass normalization  
4. Saves the dataset to:

```
data/regression_1src/dataset_1src.npz
```

The saved file contains:

- `X` — input tensor of shape `(N, 4, num_angles)`  
  channels: `[Re(E), Im(E), Re(H), Im(H)]`  
- `Y` — regression targets $\left(\rho_s,\\,\phi_s\right)$  
- `theta_obs` — observation angles  
- `ymax_E`, `ymax_H` — normalization constants  
- `R` — domain radius

This dataset is used in the next step to train the single‑source regression model.


## 4.2. Regression I — Training the Single‑Source Localization Model

After generating the dataset, we train a multitask regression model that
predicts the source location  
$$\left(\rho_s,\\,\phi_s\right)$$
and the source strength $I$ from the boundary fields.

Run the training script:

```bash
python scripts/train_1src_model.py
```

This launches the full training pipeline:

1. Loads `dataset_1src.npz`
2. Splits into train/validation sets
3. Builds the multitask network with shared encoder
4. Computes the total loss:
   - localization loss  
   - strength loss  
   - field-consistency loss via the surrogate forward model  
   - uncertainty weighting using $s_{xy},\\,s_I,\\,s_f$
5. Saves checkpoints to:

```
models/regression_1src/
```

Training stops early when validation loss stops improving. The best-performing
checkpoint is stored automatically.


## 4.3. Regression I — Evaluation

**Regression I — Accuracy**

To evaluate the performance of the single‑source regression model, we compute
absolute and relative errors for all predicted quantities:

- Cartesian localization error  
  $$\left(x,\\,y\right)$$
- Polar errors  
  $$\rho,\\;\phi$$
- Strength error  
  $$I$$
- Relative errors  
  $$\rho_{\mathrm{rel}} = \frac{\rho_{\mathrm{abs}}}{\max\left(\rho_{\mathrm{true}}, 10^{-12}\right)}$$  
  $$I_{\mathrm{rel}} = \frac{I_{\mathrm{abs}}}{\max\left(I_{\mathrm{true}}, 10^{-12}\right)}$$

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_1src_accuracy import evaluate
out = evaluate(model, X_test, Y_test, device="cpu")
print(out)
```

The returned dictionary contains summary statistics (mean, p50, p90, p99) for:

- `xy_abs`
- `rho_abs`
- `phi_abs`
- `I_abs`
- `rho_rel`
- `I_rel`

These metrics quantify localization accuracy, angular precision, and strength
prediction quality.


**Regression I — Error Tables (Full Error Arrays + Summaries)**

To analyze the full error distributions of the single‑source regression model,
we compute absolute and relative errors for all predicted quantities:

- Cartesian localization error  
  $$\left(x,\\,y\right)$$

- Polar absolute errors  
  $$\rho,\\;\phi$$

- Strength absolute error  
  $$I$$

- Relative errors  
  $$\rho_{\mathrm{rel}} = \dfrac{\rho_{\mathrm{abs}}}{\max\left(\rho_{\mathrm{true}},\\,10^{-12}\right)}$$  
  $$I_{\mathrm{rel}} = \dfrac{I_{\mathrm{abs}}}{\max\left(I_{\mathrm{true}},\\,10^{-12}\right)}$$

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_1src_error_tables import evaluate
out = evaluate(model, X_test, Y_test, device="cpu")
```

The returned dictionary contains:

• Full error arrays (as Python lists)
  - `xy_abs`, `rho_abs`, `phi_abs`, `I_abs`, `rho_rel`, `I_rel`

• Summary statistics for each error type
  - mean  
  - p50 (median)  
  - p90  
  - p99  

This module is ideal for generating histograms, violin plots, and detailed
statistical analyses of the model’s performance across the entire test set.


**Regression I — Noise Robustness Evaluation**

To assess how the single‑source regression model behaves under measurement noise,
we evaluate its performance across multiple Gaussian noise levels $\sigma$.
For each noise level, we compute:

- Cartesian localization error  
  $$\left(x,\\,y\right)$$

- Polar absolute errors  
  $$\rho,\\;\phi$$

- Strength absolute error  
  $$I$$

- Relative errors  
  $$\rho_{\mathrm{rel}} = \dfrac{\rho_{\mathrm{abs}}}{\max\left(\rho_{\mathrm{true}},\\,10^{-12}\right)}$$  
  $$I_{\mathrm{rel}} = \dfrac{I_{\mathrm{abs}}}{\max\left(I_{\mathrm{true}},\\,10^{-12}\right)}$$

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_1src_noise_robustness import evaluate
out = evaluate(model, X_test, Y_test, device="cpu")
```

The returned dictionary contains:

- the list of tested noise levels  
- summary statistics (mean, p50, p90, p99) for each error type at each noise level

This module is essential for quantifying how sensitive the model is to noisy
boundary measurements and for validating robustness in realistic scenarios.


**Regression I — Inference Timing Evaluation**

To measure the inference speed of the single‑source regression model, we compute:

- **time per sample** (ms), using batch size 32 as reference  
  $$\text{time\\_per\\_sample\\_ms} = 1000 \times \text{time\\_per\\_sample}$$

- **throughput** (samples per second)  
  $$\text{throughput} = \dfrac{1}{\text{time\\_per\\_sample}}$$

- **batch‑scaling performance** for batch sizes  
  $$\left(1,\\,8,\\,32,\\,128\right)$$  
  measuring how inference time per sample changes with batch size

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_1src_timing import evaluate
out = evaluate(model, X_test, Y_test, device="cpu")
```

The returned dictionary contains:

- `time_per_sample_ms` — latency per sample  
- `throughput_samples_per_sec` — inference throughput  
- `batch_scaling` — timing for batch sizes 1, 8, 32, 128

This module is essential for profiling model performance and comparing hardware
configurations or model variants.


**Regression I — Full Evaluation Suite**

To run the complete evaluation pipeline for the single‑source regression model,
use the `run_all` module. It automatically loads:

- the dataset  
  `data/regression_1src/dataset_1src.npz`

- the latest checkpoint  
  `models/regression_1src/best_epoch_xxxx.pth`

and executes the full evaluation suite:

1. **Accuracy**  
   Absolute and relative errors for  
   $$\left(x,\\,y\right),\\;\rho,\\;\phi,\\;I$$

2. **Error Tables**  
   Full error arrays + summary statistics (mean, p50, p90, p99)

3. **Noise Robustness**  
   Performance under Gaussian noise levels  
   $$\sigma\in\left(0.0,\\,0.01,\\,0.03,\\,0.05,\\,0.10\right)$$

4. **Timing**  
   Inference latency, throughput, and batch‑scaling  
   $$\left(1,\\,8,\\,32,\\,128\right)$$

Run the full evaluation:

```python
from inverse_source_em.evaluation.regression_1src_run_all import run_all
out = run_all(project_root=".")
```

The returned dictionary contains:

- `overall_status` — `"passed"` or `"failed"`  
- `results` — detailed outputs from all evaluation modules

This script provides a complete diagnostic snapshot of model performance,
robustness, and computational efficiency.


## 5.1. Regression II — Two‑Source Dataset Generation

To generate the dataset for the two‑source localization problem, use the
top‑level script `make_2src_dataset.py`. Each sample contains two sources with
polar coordinates  

$$
\left(\rho_1,\phi_1\right),\quad\left(\rho_2,\phi_2\right)
$$

and strengths $I_1,I_2$, and the corresponding boundary fields $E_r,E_i,H_r,H_i$ computed via the canonical surrogate model.

Run from the project root:

```bash
python make_2src_dataset.py
```

The script:

1. Defines the observation angles  
2. Loads the surrogate models  
3. Samples two‑source configurations  
4. Computes full boundary fields  
5. Splits into train/test sets  
6. Saves the dataset to:

```
data/regression_2src/
```

The generated file is named:

```
dataset_2src_fullfield_<NUM_ANGLES>obs_<N_SAMPLES>k.npz
```

This dataset is the foundation for training the Regression II multitask model.


## 5.2. Regression II — Training the Two‑Source Model

This script trains the multitask neural network that predicts the parameters of
two point sources:  

$$
\left(\rho_1,\phi_1\right),\quad\left(\rho_2,\phi_2\right),\quad I_1,I_2
$$
  

The model is trained on the full‑field dataset  

$$
\left(E_r,E_i,H_r,H_i\right)
$$

generated by the canonical surrogate models.

Run from the project root:

```bash
python train_2src_model.py
```

The script performs:

1. Dataset loading and scaling  
2. Construction of training and test DataLoaders  
3. Model instantiation (multitask architecture)  
4. Full training loop with early stopping and tail‑weighted losses  
5. Saving:
   - the best model checkpoint  
   - the full training logs (CSV)

Outputs are stored in:

```
models/
    best_model_2src.pth
    training_logs_2src.csv
```

This script is the core training pipeline for the Regression II model.


## 5.3. Regression II — Evaluation

**Regression II — Accuracy (Permutation‑Invariant)**

The two‑source regression model must handle permutation invariance: the network
predicts two sources, but their ordering is arbitrary. For each sample, we
evaluate both possible assignments:

$$
\left(\text{predA}\rightarrow\text{trueA},\\,\text{predB}\rightarrow\text{trueB}\right),
\qquad
\left(\text{predA}\rightarrow\text{trueB},\\,\text{predB}\rightarrow\text{trueA}\right)
$$

and keep the assignment with the smaller total distance error. Distances are
computed in the 2D output space:

$$
d =  \left(x_{\mathrm{pred}},\\,y_{\mathrm{pred}}\right) - \left(x_{\mathrm{true}},\\,y_{\mathrm{true}}\right) 
$$

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_2src_accuracy import evaluate
out = evaluate(model, X_test, Y_test, device="cpu")
```

The returned dictionary contains:

- `mean_distA`, `mean_distB` — mean distance errors for each source  
- `mean_dist_max` — mean of the per‑sample maximum distance  
- `p99_distA`, `p99_distB`, `p99_dist_max` — 99th‑percentile errors  

This module provides the core accuracy metrics for the two‑source localization
task under permutation invariance.


**Regression II — Error Tables (Permutation‑Invariant)**

This module computes detailed error tables for the two‑source regression model,
handling permutation invariance by evaluating both assignments:

$$
\left(\text{predA}\rightarrow\text{trueA},\\,\text{predB}\rightarrow\text{trueB}\right),
\qquad
\left(\text{predA}\rightarrow\text{trueB},\\,\text{predB}\rightarrow\text{trueA}\right)
$$

For each sample, the assignment with the smaller total error is selected.

The module computes absolute errors for:

- Cartesian distances

$$
d =\left(x_{\mathrm{pred}},\\,y_{\mathrm{pred}}\right)-\left(x_{\mathrm{true}},\\,y_{\mathrm{true}}\right)
$$

-Radii

$$
\rho =\left(x,\\,y\right)
$$

- Angles

$$
\phi=\text{arctan2}\left(y,\\,x\right)
$$

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_2src_error_tables import evaluate
out = evaluate(model, X_test, Y_test, device="cpu")
```

The returned dictionary contains summary statistics (mean, median, std, p90, p95,
p99, max) for:

- `distA`, `distB`, `dist_max`  
- `rhoA`, `rhoB`, `rho_max`  
- `phiA`, `phiB`, `phi_max`  

This module provides a full statistical characterization of the model’s
performance across all geometric components.


**Regression II — Noise Robustness Evaluation**

This module evaluates how the two‑source regression model behaves under
Gaussian noise added to the input fields. Noise is scaled feature‑wise:

$$
X_{\mathrm{noisy}} = X + \sigma\\,X_{\mathrm{std}}\\,\varepsilon,
\qquad
\varepsilon \sim \mathcal{N}\left(0,\\,1\right)
$$

Permutation invariance is handled by evaluating both assignments:

$$
\left(\text{predA}\rightarrow\text{trueA},\\,\text{predB}\rightarrow\text{trueB}\right),
\qquad
\left(\text{predA}\rightarrow\text{trueB},\\,\text{predB}\rightarrow\text{trueA}\right)
$$

and selecting the assignment with the smaller total error.

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_2src_noise_robustness import evaluate
out = evaluate(model, X_test, Y_test, noise_levels=[0.0, 0.01, 0.03, 0.05], device="cpu")
```

For each noise level, the returned metrics include:

- `mean_dmax` — mean of the per‑sample maximum distance error  
- `p99_dmax` — 99th‑percentile of the per‑sample maximum distance error  

This module quantifies the stability of the model under noisy boundary
measurements and is essential for validating robustness in realistic scenarios.


**Regression II — Timing Evaluation**

This module measures the inference speed of the two‑source regression model.
Permutation invariance is applied internally for correctness, but timing is
dominated by the forward pass.

For a batch of size $B$, the mean sample time is:

$$
t_{\mathrm{sample}} = \frac{t_{\mathrm{batch}}}{B}
$$

Run the evaluation:

```python
from inverse_source_em.evaluation.regression_2src_timing import evaluate
out = evaluate(model, X_test, Y_test, device="cpu")
```

The returned dictionary contains:

- `mean_batch_time_ms` — average inference time per batch  
- `mean_sample_time_ms` — average inference time per sample  

This module provides a hardware‑agnostic measure of model efficiency and is
useful for comparing architectures or deployment configurations.


**Regression II — Unified Evaluation Runner**

This script executes the complete evaluation suite for the two‑source regression
model. It loads the trained checkpoint, loads the test split of the dataset, and
runs:

1. **Accuracy** (permutation‑invariant)  
2. **Error Tables** (detailed geometric errors)  
3. **Noise Robustness** (Gaussian perturbations)  
4. **Timing** (inference latency)

Permutation invariance is handled by evaluating both assignments:

$$
\left(\text{predA}\rightarrow\text{trueA},\\,\text{predB}\rightarrow\text{trueB}\right),
\qquad
\left(\text{predA}\rightarrow\text{trueB},\\,\text{predB}\rightarrow\text{trueA}\right)
$$

and selecting the assignment with the smaller total error.

Run the full evaluation:

```python
from inverse_source_em.evaluation.regression_2src_run_all import run_all
out = run_all(project_root=".")
```

The returned dictionary contains:

- `status` — `"passed"` or `"failed"`  
- `results` — outputs from all evaluation modules:
  - `accuracy`
  - `error_tables`
  - `noise_robustness`
  - `timing`

This script provides a complete diagnostic snapshot of model performance,
robustness, and computational efficiency for the two‑source localization task.


## 6.1. Regression III — Three‑Source Dataset Generation

This script generates the full set of 3‑source regression datasets (stages 1–8)
using the modular pipeline:

```
inverse_source_em.data.generator_3src.create_3src_datasets
```

Each sample contains three point sources with polar coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

Run from the project root:

```bash
python make_3src_dataset.py
```

The script generates datasets for stages 1–8, each containing:

- sampled 3‑source geometries  
- full boundary fields  
- train/test splits  
- saved `.npz` files under:

```
data/regression_3src/
```

This dataset family is the foundation for training the 3‑source regression model.


## 6.2. Regression III — Training the Three‑Source Model

This script launches the full curriculum training pipeline for the 3‑source
regression model. It loads the datasets for stages 1–8 and trains a unified
multitask network on progressively more complex 3‑source geometries.

Each sample contains three point sources with polar coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

Run from the project root:

```bash
python train_3src_model.py
```

The script automatically:
- locates the 3‑source datasets  
- initializes the curriculum (stages 1–8)  
- trains the model  
- saves checkpoints under:

```
models/regression_3src/
```

This is the main training entry point for the 3‑source regression pipeline.


## 6.3. Regression III — Evaluation

**Regression III — Accuracy**

This module evaluates the clean (noise‑free) accuracy of the 3‑source regression
model. Each evaluation sample contains three point sources with polar
coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

The model predicts $\rho$, $\cos\phi$, $\sin\phi$ for each source, which are
converted to Cartesian coordinates:  

$$
x = \rho \cos\phi, \qquad y = \rho \sin\phi
$$

Run the evaluation:

```bash
python accuracy.py
```

The module reports:

- $R^2$ scores for each source (A, B, C)  
- mean absolute error (MAE) in Cartesian space  

This provides the baseline clean‑accuracy benchmark for the 3‑source regression
pipeline.


**Regression III — Error Tables (Clean Evaluation)**

This module computes detailed Cartesian error statistics for the 3‑source
regression model. Each evaluation sample contains three point sources with
polar coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

The model predicts $\rho$, $\cos\phi$, $\sin\phi$ for each source, which are
converted to Cartesian coordinates:  

$$
x = \rho \cos\phi, \qquad y = \rho \sin\phi
$$

Run the evaluation:

```bash
python error_tables.py
```

The module reports, for each source (A, B, C):

- mean absolute error (MAE)  
- root‑mean‑square error (RMSE)  
- median error  

It also reports the **max‑triplet error**:  

$$
e_{\mathrm{max}} = \max\left( e_A,\\,e_B,\\,e_C \right)
$$

This provides a full statistical characterization of the model’s geometric
accuracy in Cartesian space.


**Regression III — Shared Evaluation Utilities**

The file `eval_utils_3src.py` contains all shared functionality used by the
evaluation modules of the 3‑source regression pipeline. Each evaluation sample
contains three point sources with polar coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

The utilities include:

- model and scaler loading  
- surrogate forward model  
- canonical ordering of the three sources  
- angular difference helper  
- full forward model for boundary fields  
- evaluation dataset generator (geometry levels 1–8)  
- forward‑pass helpers  
- error metrics (MAE, $R^2$, Cartesian distance)

All evaluation modules (`accuracy.py`, `error_tables.py`,
`noise_robustness.py`, `timing.py`, `run_all.py`) depend on this file.


**Regression III — Noise Robustness Evaluation**

This module evaluates how the 3‑source regression model behaves when noise is
added to random observation angles. Each evaluation sample contains three point
sources with polar coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

For a noise fraction $\eta$, a proportion $\eta$ of the observation angles is
perturbed by Gaussian noise:  

$$
X_{\mathrm{noisy}} = X + \sigma\,\varepsilon,
\qquad
\varepsilon \sim \mathcal{N}\left(0,\\,1\right)
$$

Run the evaluation:

```bash
python noise_robustness.py
```

For each noise level, the module reports:

- $R^2$ scores for sources A, B, C  
- mean absolute error (MAE)  
- error percentiles (50, 75, 90, 95, 99)  
- maximum Cartesian error  

This module quantifies the robustness of the 3‑source regression model under
noisy boundary measurements.


**Regression III — Timing Benchmark**

This module measures the computational performance of the 3‑source regression
pipeline. Each evaluation sample contains three point sources with polar
coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

The benchmark reports:

- model + scaler load time  
- surrogate load time  
- dataset generation time  
- scaling time  
- forward‑pass time  
- Cartesian conversion time  
- throughput  

  $$
  \text{throughput} = \frac{N_{\mathrm{eval}}}{t_{\mathrm{forward}}}
  $$

Run the benchmark:

```bash
python timing.py
```

This module provides a hardware‑agnostic measure of inference efficiency for the
3‑source regression model.


**Regression III — Unified Evaluation Suite**

This script runs the full evaluation pipeline for the 3‑source regression
model. It sequentially executes:

1. **Accuracy evaluation**  
2. **Error tables** (MAE, RMSE, medians, max‑triplet error)  
3. **Noise‑robustness sweep**  
4. **Timing benchmarks**  

Each evaluation sample contains three point sources with polar coordinates  

$$
\left(\rho_1,\\,\phi_1\right),\quad
\left(\rho_2,\\,\phi_2\right),\quad
\left(\rho_3,\\,\phi_3\right)
$$

and strengths $I_1, I_2, I_3$, together with the boundary fields  

$$
\left(E_r,\\,E_i,\\,H_r,\\,H_i\right)
$$

computed by the canonical surrogate models.

Run the full suite:

```bash
python run_all.py
```

The script prints a consolidated summary and returns a dictionary containing:

- accuracy metrics  
- error‑table statistics  
- noise‑robustness results  
- timing benchmarks  

This is the recommended entry point for validating the full performance profile
of the 3‑source regression model.
