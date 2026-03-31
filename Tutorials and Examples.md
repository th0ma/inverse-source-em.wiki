# Tutorials & Examples

This section provides practical, end‑to‑end examples that demonstrate how to use the
`inverse_source_em` package in real workflows. Each tutorial focuses on a specific
component of the inverse pipeline—surrogate modeling, classification, regression, and
full end‑to‑end reconstruction. The goal is to offer clear, reproducible, research‑grade
examples that help new users get started quickly while also serving as reference
implementations for advanced experimentation.

## Tutorial 1 — Surrogate Data Generation

This tutorial demonstrates how to generate surrogate datasets for the forward
electromagnetic fields $E_{\text{surf}}$ and $H_{\text{surf}}$. These datasets are used
to train neural surrogate models that approximate the analytical TM forward operator.

The dataset generation pipeline consists of:

1. instantiating the analytical PhysicsTM solver  
2. sampling random source locations  
3. computing boundary fields at a chosen number of angles  
4. saving the dataset in `.npz` format  
5. validating shapes, dtypes, and numerical ranges  


### 1. Running the Script

From the project root:
```bash
python make_surrogate_dataset.py
data/surrogate/Esurf.npz
data/surrogate/Hsurf.npz
```
Default settings:

-   10000 sampled sources
-   72 observation angles

To customize:
`python make_surrogate_dataset.py -s 20000 -a 128`

### 2. What the Script Does

#### a) Instantiate the physics solver
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
phys = PhysicsTM()
```
This provides the analytical TM‑polarized forward model.

#### b) Instantiate the surrogate data generator
```python
from inverse_source_em.data.generator_surrogate import SurrogateDataGenerator

gen = SurrogateDataGenerator(
    physics=phys,
    output_dir="data/surrogate",
    num_angles=args.angles,
    rho_min=0.01,
    rho_max=0.99
)
```
The generator handles:

-   sampling source locations
-   computing boundary fields
-   formatting data into (X, Y) pairs
-   saving `.npz` files
    

#### c) Generate Esurf and Hsurf datasets
```python
X_E, Y_E = gen.generate(kind="Esurf", n_sources=args.sources)
gen.save_npz(X_E, Y_E, "Esurf.npz")

X_H, Y_H = gen.generate(kind="Hsurf", n_sources=args.sources)
gen.save_npz(X_H, Y_H, "Hsurf.npz")
```
Each dataset contains:

-   `X`: shape `(N*M, 5)`
-   `Y`: shape `(N*M, 2)`

where:

-   N = number of sampled sources
-   M = number of observation angles
    

#### d) Validation report
```python
def report_dataset(path):
    data = np.load(path)
    X, Y = data["X"], data["Y"]

    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
    print("X dtype:", X.dtype)
    print("Y dtype:", Y.dtype)
    print("X min/max:", X.min(), X.max())
    print("Y min/max:", Y.min(), Y.max())
```
This ensures:

-   correct shapes
-   correct dtypes
-   no NaN/Inf values
    
### 3. Dataset Structure

Each `.npz` file contains:
```
X: (N*M, 5)
    [rho, phi, angle, field_real, field_imag]

Y: (N*M, 2)
    [rho, phi]   (true source location)
```
This format is used directly by the surrogate training pipeline.

### Summary

In this tutorial you learned how to:

-   generate surrogate datasets for Esurf and Hsurf
-   customize the number of sources and angles
-   understand the structure of the generated `.npz` files
-   validate the dataset using the built‑in report

These datasets are the foundation for training the neural surrogate models in the next tutorial.

## Tutorial 2 — Surrogate Training

This tutorial demonstrates how to train neural surrogate models for the forward
electromagnetic fields $E_{\text{surf}}$ and $H_{\text{surf}}$. These models learn to
approximate the analytical TM forward operator and are used for fast field synthesis
and physics‑aware losses in downstream tasks.

The training pipeline consists of:

1. loading the surrogate datasets generated in Tutorial 1  
2. building two SurrogateMLP models (one for Esurf, one for Hsurf)  
3. training each model with fixed hyperparameters  
4. saving the trained weights into the `models/` directory  

Training uses:

- early stopping (patience = 20)  
- maximum 200 epochs  
- automatic CPU/GPU selection  

### 1. Running the Script

From the project root:

```bash
python train_surrogate_models.py
```
This trains two models and saves:
```
models/surrogate_Esurf.pth
models/surrogate_Hsurf.pth
```
The script assumes that:

-   `data/surrogate/Esurf.npz`
-   `data/surrogate/Hsurf.npz`

already exist (generated in Tutorial 1).

### 2. Loading the Surrogate Datasets

Each dataset is loaded using the helper function `load_surrogate_dataset`:
```python
from inverse_source_em.training import load_surrogate_dataset

train_loader_E, val_loader_E = load_surrogate_dataset(
    filename="Esurf.npz",
    data_dir="data/surrogate",
    batch_size=512,
    device=device
)
```
This function:

-   loads the `.npz` file
-   splits into train/validation sets
-   moves tensors to the correct device
-   returns PyTorch dataloaders

The same pattern is used for `Hsurf.npz`.

### 3. Building the Surrogate Model

Both Esurf and Hsurf use the same architecture:
```python
from inverse_source_em.surrogate import SurrogateMLP

model_E = SurrogateMLP(
    input_dim=5,
    output_dim=2,
    hidden_dim=128,
    num_layers=4,
    activation="relu"
)
```
Model details:

-   input: 5‑dimensional feature vector
-   output: 2‑dimensional field value
-   4 hidden layers
-   ReLU activation
-   float64 precision (set globally in the script)
    

### 4. Training the Surrogate

Training is handled by the high‑level function `train_surrogate`:
```python
from inverse_source_em.training import train_surrogate

train_surrogate(
    model=model_E,
    train_loader=train_loader_E,
    val_loader=val_loader_E,
    save_path="models/surrogate_Esurf.pth",
    lr=1e-3,
    max_epochs=200,
    patience=20,
    device=device
)
```
This function performs:

-   Adam optimizer setup
-   validation monitoring
-   early stopping
-   checkpoint saving
-   automatic device placement

The same procedure is repeated for the Hsurf model.

### 5. Saving the Trained Models

After training completes, the script saves:
```
models/surrogate_Esurf.pth
models/surrogate_Hsurf.pth
```
These files contain the learned weights and can be loaded later for:

-   fast forward prediction
-   physics‑aware losses
-   evaluation
-   full inverse pipeline reconstruction
    

### Summary

In this tutorial you learned how to:

-   load surrogate datasets for Esurf and Hsurf
-   build SurrogateMLP models
-   train each model with early stopping
-   save the trained weights into the `models/` directory

These surrogate models form the foundation of the fast forward operator used throughout the inverse reconstruction pipeline.

## Tutorial 3 — Surrogate Evaluation (API Consistency)

This tutorial demonstrates how to evaluate the API consistency of the surrogate
forward models. The goal is to verify that the analytical model (PhysicsTM), the
learned surrogate (SurrogateEM), and the high‑level wrapper (SurrogateWrapper)
all expose a unified forward interface:

- `Esurf(rho, phi_s, theta)`  
- `Hsurf(rho, phi_s, theta)`

The evaluation checks only **API behavior** (shapes, types), not numerical accuracy.

### 1. What the Evaluation Tests

For each model (physics, surrogate, wrapper), the evaluation verifies that:

1. **Scalar input**  
   - calling `Esurf(rho, phi, theta_scalar)`  
   - returns a scalar

2. **Array input**  
   - calling `Esurf(rho, phi, theta_array)`  
   - returns an array with the same shape as `theta_array`

3. **Integer input**  
   - calling `Esurf(rho, phi, num_angles)`  
   - returns an array of length `num_angles`

If all three conditions pass, the model is considered API‑consistent.


### 2. Running the Evaluation

The evaluation is performed by the function:

```python
from evaluation.surrogates.api_tests import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)
```
Then run:
```python
results = evaluate(phys, sur, wrap)
print(results)
```
### 3. Internal Structure of the Evaluation

The evaluation uses a helper function `_evaluate_single_model`:
```python
metrics = _evaluate_single_model(model, phys_R)
```
This function tests:

-   scalar input
-   array input
-   integer input

and returns a dictionary:
```
{
    "scalar_ok": True/False,
    "array_ok":  True/False,
    "int_ok":    True/False,
    "model_passed": True/False
}
```
### 4. Returned Result Format

The final output has the standardized structure:
```
{
    "module": "api_tests",
    "status": "passed" | "failed",
    "metrics": {
        "phys": {...},
        "sur":  {...},
        "wrap": {...}
    }
}
```
-   `"status"` is `"passed"` only if **all three models** pass.
-   `"metrics"` contains detailed per‑model results.
    

### 5. Example Output

A typical successful evaluation looks like:
```
{
    "module": "api_tests",
    "status": "passed",
    "metrics": {
        "phys": {"scalar_ok": True, "array_ok": True, "int_ok": True, "model_passed": True},
        "sur":  {"scalar_ok": True, "array_ok": True, "int_ok": True, "model_passed": True},
        "wrap": {"scalar_ok": True, "array_ok": True, "int_ok": True, "model_passed": True}
    }
}
```
If any model fails, `"status"` becomes `"failed"`.

### Summary

In this tutorial you learned how to:

-   evaluate API consistency for PhysicsTM, SurrogateEM, and SurrogateWrapper
-   verify correct behavior for scalar, array, and integer inputs
-   interpret the standardized evaluation output

This evaluation ensures that all forward models expose a unified interface, enabling seamless integration into the full inverse reconstruction pipeline.

## Tutorial 4—Surrogate Broadcasting Evaluation

This evaluation checks whether the surrogate forward models correctly support
broadcasting over vectorized inputs. Broadcasting is required for efficient
batch evaluation of the forward operator, especially inside physics‑aware losses
or large‑scale sampling loops.

The analytical model `PhysicsTM` does **not** support broadcasting, so this test
applies only to:

- `SurrogateEM`
- `SurrogateWrapper`

The evaluation verifies that both `Esurf` and `Hsurf` correctly handle vectorized
inputs of equal length:

- `rho`: shape `(N,)`
- `phi_s`: shape `(N,)`
- `theta`: shape `(N,)`

Expected output:

- `Esurf(rho, phi_s, theta)` → shape `(N,)`
- `Hsurf(rho, phi_s, theta)` → shape `(N,)`

This test checks only **API behavior** (shapes), not numerical accuracy.

---

### 1. Running the Evaluation

The evaluation function is:

```python
from evaluation.surrogates.broadcasting import evaluate
```
You must provide:

-   a `PhysicsTM` instance (only for radius `R`)
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```

### 2. What the Evaluation Does

The core test is implemented in `_evaluate_single_model`:
```python
rho   = np.array([0.3*R, 0.5*R, 0.8*R])
phi   = np.array([0.0, 1.0, 2.0])
theta = np.array([0.1, 0.5, 1.0])

E = model.Esurf(rho, phi, theta)
H = model.Hsurf(rho, phi, theta)
```
The evaluation checks:

-   `E.shape == (3,)`
-   `H.shape == (3,)`

If both conditions hold, the model passes.

### 3. Returned Result Format

The evaluation returns a standardized dictionary:
```
{
    "module": "broadcasting",
    "status": "passed" | "failed",
    "metrics": {
        "sur":  {...},
        "wrap": {...}
    }
}
```
Each entry contains:
```
{
    "E_shape_ok": True/False,
    "H_shape_ok": True/False,
    "model_passed": True/False
}
```
The global `"status"` is `"passed"` only if **both** surrogate models pass.

### 4. Example Output

A successful evaluation typically looks like:
```
{
    "module": "broadcasting",
    "status": "passed",
    "metrics": {
        "sur":  {"E_shape_ok": True, "H_shape_ok": True, "model_passed": True},
        "wrap": {"E_shape_ok": True, "H_shape_ok": True, "model_passed": True}
    }
}
```
If any shape check fails, `"status"` becomes `"failed"`.

### Summary

In this tutorial you learned how to:

-   evaluate broadcasting behavior for surrogate forward models
-   verify correct handling of vectorized `(rho, phi, theta)` inputs
-   interpret the standardized evaluation output

Broadcasting support is essential for efficient batch evaluation and is required by many downstream components of the inverse reconstruction pipeline.

## Tutorial 5 — Surrogate Error Maps Evaluation

This evaluation measures the numerical accuracy of the surrogate forward models
by comparing them directly against the analytical PhysicsTM model on a fixed
two‑dimensional grid in the $(\rho, \theta)$ domain.

Unlike API‑based tests, this module evaluates **numerical error**, computing
absolute and relative discrepancies between:

- $E_{\text{phys}}$ vs. $E_{\text{sur}}$
- $H_{\text{phys}}$ vs. $H_{\text{sur}}$

The evaluation returns only **summary metrics** (no plots, no full error arrays)
to keep the output lightweight and reproducible.

---

### 1. Evaluation Domain

The error maps are computed on a fixed grid:

- $\rho \in [0.1R, 0.9R]$ with `Nr = 80` samples  
- $\theta \in [0, 2\pi)$ with `Nt = 200` samples  

This grid is chosen for:

- good angular resolution  
- dense radial sampling  
- reproducibility across runs  

---

### 2. Error Definitions

For each grid point $(\rho_i, \theta_j)$ the evaluation computes:

- **Absolute error**  
  $$
  \text{ERR\_abs} = |E_{\text{phys}} - E_{\text{sur}}|
  $$

- **Relative error**  
  $$
  \text{ERR\_rel} = \frac{|E_{\text{phys}} - E_{\text{sur}}|}{|E_{\text{phys}}| + 10^{-12}}
  $$

The same formulas apply to $H_{\text{surf}}$.

The small constant $10^{-12}$ prevents division by zero.

---

### 3. Running the Evaluation

The evaluation function is:

```python
from evaluation.surrogates.error_maps import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance (ignored in this test)

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```
### 4. What the Evaluation Computes

The module loops over the (ρ,θ) grid:
```python
E_phys = phys.Esurf(r, 1.0, th)
H_phys = phys.Hsurf(r, 1.0, th)

E_sur = sur.Esurf(r, 1.0, th)
H_sur = sur.Hsurf(r, 1.0, th)
```
Then fills four error maps:

-   `E_abs`, `H_abs`
-   `E_rel`, `H_rel`

Finally, it computes summary statistics:
```
E_abs_max, E_abs_mean
E_rel_max, E_rel_mean
H_abs_max, H_abs_mean
H_rel_max, H_rel_mean
```
These metrics quantify:

-   worst‑case error
-   average error
-   absolute vs. relative discrepancy
    

### 5. Returned Result Format

The evaluation returns a standardized dictionary:
```
{
    "module": "error_maps",
    "status": "passed" | "failed",
    "metrics": {
        "E_abs_max": ...,
        "E_abs_mean": ...,
        "E_rel_max": ...,
        "E_rel_mean": ...,
        "H_abs_max": ...,
        "H_abs_mean": ...,
        "H_rel_max": ...,
        "H_rel_mean": ...
    }
}
```
The `"status"` is `"failed"` only if any metric is NaN or infinite.

### 6. Example Output

A typical successful evaluation might look like:
```
{
    "module": "error_maps",
    "status": "passed",
    "metrics": {
        "E_abs_max": 0.0123,
        "E_abs_mean": 0.0018,
        "E_rel_max": 0.045,
        "E_rel_mean": 0.006,
        "H_abs_max": 0.0101,
        "H_abs_mean": 0.0015,
        "H_rel_max": 0.038,
        "H_rel_mean": 0.005
    }
}
```
### Summary

In this tutorial you learned how to:

-   evaluate numerical accuracy of surrogate forward models
-   compute absolute and relative error maps on a fixed $(\rho,\theta)$ grid
-   interpret summary metrics for $E_\text{surf}$ and $H_\text{surf}$
-   understand how surrogate accuracy varies across the domain

This evaluation provides a quantitative measure of how closely the surrogate approximates the analytical PhysicsTM model.

## Tutorial 6 — Surrogate Interpolation Error Evaluation

This evaluation measures the surrogate model’s interpolation accuracy across the
full 3D input space:

- $\rho_s \in [0.1R, 0.9R]$
- $\phi_s \in [0, 2\pi]$
- $\theta \in [0, 2\pi]$

Unlike grid‑based error maps, this module samples **random points** in the domain
and evaluates the surrogate’s ability to interpolate smoothly and accurately
between training samples.

This test evaluates **numerical accuracy**, not API behavior.

### 1. Evaluation Domain and Sampling

The module samples:

- `N = 5000` random points  
- uniformly across the full $(\rho_s, \phi_s, \theta)$ domain  

Sampling is random but reproducible if the caller sets NumPy seeds.

Example:

```python
np.random.seed(0)
```
The sampled arrays have shape `(N,)`:

-   `rho_rand`
-   `phi_rand`
-   `theta_rand`
    

### 2. Error Definitions

For each sampled point, the evaluation computes:

-   **Absolute error** $$ \Delta E = E_{\text{phys}} - E_{\text{sur}} $$
    
-   **Relative error** $$ \text{ERR}_E = \frac{|\Delta E|}{|E_{\text{phys}}| + 10^{-12}} $$
    

The same definitions apply to Hsurf.

The small constant 10−12 prevents division by zero.

### 3. Running the Evaluation

The evaluation function is:
```python
from evaluation.surrogates.interpolation import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance (ignored in this test)

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```
### 4. Vectorized vs. Non‑Vectorized Evaluation

The surrogate is evaluated **vectorized**:
```python
E_sur = sur.Esurf(rho_rand, phi_rand, theta_rand)
H_sur = sur.Hsurf(rho_rand, phi_rand, theta_rand)
```
The analytical PhysicsTM model is evaluated **point‑by‑point**:
```python
E_phys = np.array([
    phys.Esurf(rho_rand[i], phi_rand[i], theta_rand[i])
    for i in range(N)
])
```
This reflects the fact that PhysicsTM does not support broadcasting.

### 5. Summary Metrics

The evaluation computes:

-   mean relative error
-   median relative error
-   max relative error
-   95th percentile relative error

for both $E_\text{surf}$ and $H_\text{surf}$.

Returned structure:
```
{
    "module": "interpolation",
    "status": "passed" | "failed",
    "metrics": {
        "E_rel_mean":   ...,
        "E_rel_median": ...,
        "E_rel_max":    ...,
        "E_rel_p95":    ...,
        "H_rel_mean":   ...,
        "H_rel_median": ...,
        "H_rel_max":    ...,
        "H_rel_p95":    ...
    }
}
```
The `"status"` is `"failed"` only if any metric is NaN or infinite.

### 6. Example Output

A typical successful evaluation might look like:
```
{
    "module": "interpolation",
    "status": "passed",
    "metrics": {
        "E_rel_mean":   0.0041,
        "E_rel_median": 0.0028,
        "E_rel_max":    0.091,
        "E_rel_p95":    0.012,
        "H_rel_mean":   0.0037,
        "H_rel_median": 0.0025,
        "H_rel_max":    0.084,
        "H_rel_p95":    0.011
    }
}
```
### Summary

In this tutorial you learned how to:

-   evaluate surrogate interpolation accuracy across the full 3D input domain
-   compute relative errors at randomly sampled points
-   compare surrogate predictions against the analytical PhysicsTM model

This evaluation provides a global measure of how well the surrogate interpolates between training samples.

## Tutorial 7 — Maxwell Consistency Evaluation

This evaluation checks whether a model’s predicted magnetic field $H_{\text{surf}}(\theta)$
is physically consistent with its electric field $E_{\text{surf}}(\theta)$ according to the
Maxwell boundary condition for TM polarization:

$$
H_{\text{surf}}(\theta)
= \frac{1}{\omega \mu_0}
\left. \frac{\partial E}{\partial \rho} \right|_{\rho = R}.
$$

Using its series representation, `PhysicsTM` can compute the radial derivative
$\partial E / \partial \rho$ at $\rho = R$ and reconstruct $H_{\text{surf}}(\theta)$.
This provides a **physically exact reference** for checking whether:

- `PhysicsTM`  
- `SurrogateEM`  
- `SurrogateWrapper`  

produce $H_{\text{surf}}(\theta)$ values consistent with their corresponding
$E_{\text{surf}}(\theta)$.

This test evaluates **physical consistency**, not numerical accuracy with respect to PhysicsTM.

---

### 1. What the Evaluation Computes

For each model, the evaluation computes:

- **Direct magnetic field**  
  $H_{\text{direct}}(\theta)$ from the model’s own `Hsurf`

- **Reconstructed magnetic field**  
  $H_{\text{fromE}}(\theta)$ computed via the Maxwell relation using  
  the derivative of $E_{\text{surf}}(\theta)$

Then it measures:

- maximum absolute error  
- relative error normalized by $\max |H_{\text{direct}}|$

These metrics quantify whether the model’s $E$ and $H$ fields satisfy the Maxwell boundary condition.

---

### 2. Running the Evaluation

The evaluation function is:

```python
from evaluation.surrogates.maxwell import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```

### 3. Computing HfromE(θ)

The helper function `_compute_H_from_E_derivative` uses:

-   the Fourier series coefficients
-   the derivative of Hankel functions
-   the phase factor $exp⁡(in(\theta−\phi_s))$

to compute:

$$
H_{\text{surf}}(\theta)
= \frac{1}{\omega \mu_0}
\left. \frac{\partial E}{\partial \rho} \right|_{\rho = R}
$$


This reconstruction is always performed using `PhysicsTM`, even when evaluating surrogate models.

### 4. Evaluation Grid

The evaluation uses:

-   a fixed radius $\rho_s=0.6R$
-   a fixed source angle $\phi_s=1.0$
-   a uniform angular grid of `num_angles = 400` samples

This ensures reproducibility and high angular resolution.

### 5. Summary Metrics

For each model, the evaluation returns:
```
{
    "H_abs": ...,
    "H_rel": ...,
    "model_passed": True/False
}
```
The global result has the form:
```
{
    "module": "maxwell",
    "status": "passed" | "failed",
    "metrics": {
        "phys": {...},
        "sur":  {...},
        "wrap": {...}
    }
}
```
The `"status"` is `"failed"` only if any model fails.

### 6. Example Output

A typical successful evaluation might look like:
```
{
    "module": "maxwell",
    "status": "passed",
    "metrics": {
        "phys": {"H_abs": 1e-14, "H_rel": 1e-14, "model_passed": True},
        "sur":  {"H_abs": 0.0031, "H_rel": 0.012, "model_passed": True},
        "wrap": {"H_abs": 0.0031, "H_rel": 0.012, "model_passed": True}
    }
}
```
### Summary

In this tutorial you learned how to:

-   evaluate Maxwell consistency between $E_\text{surf}$ and $H_\text{surf}$ 
    
-   reconstruct $H_{\text{surf}(\theta)}$ from the radial derivative of $E$
    
-   compare direct vs. reconstructed magnetic fields
    
-   interpret absolute and relative consistency errors
    

This evaluation ensures that surrogate models respect the fundamental Maxwell boundary condition, a key requirement for physical plausibility.

## Tutorial 8 — Periodicity Evaluation

A physically correct TM forward model must satisfy $2\pi$‑periodicity with respect
to the source azimuth $\phi_s$. This means that rotating the source by a full
revolution must not change the boundary fields:

$$
E_{\text{surf}}(\rho, \phi_s, \theta)
= E_{\text{surf}}(\rho, \phi_s + 2\pi, \theta)
$$

$$
H_{\text{surf}}(\rho, \phi_s, \theta)
= H_{\text{surf}}(\rho, \phi_s + 2\pi, \theta)
$$

This evaluation checks whether the following models satisfy this periodicity:

- `PhysicsTM`
- `SurrogateEM`
- `SurrogateWrapper`

The test measures the **maximum absolute periodicity error** for both
$E_{\text{surf}}$ and $H_{\text{surf}}$.

---

### 1. What the Evaluation Tests

For each model, the evaluation computes:

- $E_1(\theta)$ at $\phi_s$
- $E_2(\theta)$ at $\phi_s + 2\pi$
- $H_1(\theta)$ at $\phi_s$
- $H_2(\theta)$ at $\phi_s + 2\pi$

Then it measures:

- `E_abs = max |E1 - E2|`
- `H_abs = max |H1 - H2|`

If both errors are small, the model respects the required periodicity.

This test evaluates **physical consistency**, not numerical accuracy.

---

### 2. Running the Evaluation

The evaluation function is:

```python
from evaluation.surrogates.periodicity import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```
### 3. Evaluation Grid

The periodicity test uses:

-   fixed radius $\rho_s=0.6R$
-   fixed source angle $\phi_s=1.0$
-   angular grid of `num_angles = 300` samples over $\theta\in[0,2\pi)$
    

This ensures reproducibility and good angular resolution.

### 4. Returned Result Format

Each model returns:
```
{
    "E_abs": ...,
    "H_abs": ...,
    "model_passed": True/False
}
```
The full evaluation result is:
```
{
    "module": "periodicity",
    "status": "passed" | "failed",
    "metrics": {
        "phys": {...},
        "sur":  {...},
        "wrap": {...}
    }
}
```
The `"status"` is `"failed"` only if any model fails.

### 5. Example Output

A typical successful evaluation might look like:
```
{
    "module": "periodicity",
    "status": "passed",
    "metrics": {
        "phys": {"E_abs": 1e-14, "H_abs": 1e-14, "model_passed": True},
        "sur":  {"E_abs": 0.0021, "H_abs": 0.0024, "model_passed": True},
        "wrap": {"E_abs": 0.0021, "H_abs": 0.0024, "model_passed": True}
    }
}
```
### Summary

In this tutorial you learned how to:

-   evaluate $2\pi$‑periodicity with respect to the source azimuth $\phi_s$
    
-   compare field values at $\phi_s$ and $\phi_s+2\pi$
    
-   interpret absolute periodicity errors for $E_\text{surf}$ and $H_\text{surf}$
    
-   assess physical consistency of PhysicsTM and surrogate models
    

Periodicity is a fundamental physical property of TM fields, and this evaluation ensures that surrogate models respect this symmetry.

## Tutorial 9 — Rotation Invariance Evaluation

A physically correct TM forward model must satisfy rotational symmetry with
respect to the source azimuth $\phi_s$. Rotating the source by an angle $\alpha$
should produce a corresponding shift in the angular dependence of the fields:

$$
E_{\text{surf}}(\rho, \phi_s + \alpha, \theta)
\approx
E_{\text{surf}}(\rho, \phi_s, \theta - \alpha)
$$

$$
H_{\text{surf}}(\rho, \phi_s + \alpha, \theta)
\approx
H_{\text{surf}}(\rho, \phi_s, \theta - \alpha)
$$

In the Fourier domain, this corresponds to a phase shift of the modal
coefficients:

$$
F_{\text{rot}}[n] = F[n] \, e^{-i n \alpha}
$$

This evaluation checks rotational consistency for:

- `PhysicsTM`
- `SurrogateEM`
- `SurrogateWrapper`


### 1. What the Evaluation Computes

For each model:

1. Compute the base field  
   $E_{\text{base}}(\theta) = E_{\text{surf}}(\rho_s, \phi_s, \theta)$

2. Compute the rotated field  
   $E_{\text{rot}}(\theta) = E_{\text{surf}}(\rho_s, \phi_s + \alpha, \theta)$

3. Compute the FFT of the base field  
   $F = \text{FFT}(E_{\text{base}})$

4. Apply the theoretical rotation in Fourier space  
   $F_{\text{rot}}[n] = F[n] e^{-i n \alpha}$

5. Inverse FFT to obtain the reference rotated field  
   $E_{\text{ref}}(\theta) = \text{IFFT}(F_{\text{rot}})$

6. Measure errors:

- `E_abs = max |E_rot - E_ref|`
- `E_rel = E_abs / max|E_ref|`

This test evaluates **physical symmetry**, not numerical accuracy.

---

### 2. Running the Evaluation

The evaluation function is:

```python
from evaluation.surrogates.rotation import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```
### 3. Evaluation Grid

The rotation test uses:

-   fixed radius $\rho_s=0.6R$
-   fixed source angle $\phi_s=1.0$
-   rotation angle $\alpha=0.7$
-   angular grid of `num_angles = 1024` samples over $\theta\in[0,2\pi)$

The high resolution ensures accurate FFT‑based reconstruction.

### 4. Returned Result Format

Each model returns:
```
{
    "E_abs": ...,
    "E_rel": ...,
    "model_passed": True/False
}
```
The full evaluation result is:
```{
    "module": "rotation",
    "status": "passed" | "failed",
    "metrics": {
        "phys": {...},
        "sur":  {...},
        "wrap": {...}
    }
}
```
The `"status"` is `"failed"` only if any model fails.

### 5. Example Output

A typical successful evaluation might look like:
```
{
    "module": "rotation",
    "status": "passed",
    "metrics": {
        "phys": {"E_abs": 1e-14, "E_rel": 1e-14, "model_passed": True},
        "sur":  {"E_abs": 0.0035, "E_rel": 0.011, "model_passed": True},
        "wrap": {"E_abs": 0.0035, "E_rel": 0.011, "model_passed": True}
    }
}
```
### Summary

In this tutorial you learned how to:

-   evaluate rotational symmetry with respect to the source azimuth $\phi_s$
-   use FFT to construct the theoretically rotated field
-   compare direct vs. reference rotated fields
-   interpret absolute and relative rotation errors

Rotation invariance is a fundamental physical symmetry, and this evaluation ensures that surrogate models respect it.

## Tutorial 10 — Spectral Evaluation

This evaluation compares the Fourier spectra of the boundary fields
$E_{\text{surf}}(\theta)$ and $H_{\text{surf}}(\theta)$ between:

- `PhysicsTM` (reference)
- `SurrogateEM` (learned model)

The goal is to measure **spectral fidelity**: how well the surrogate reproduces
the modal content, frequency distribution, and high‑frequency behavior of the
true fields.

Unlike pointwise error tests, this evaluation focuses on the **frequency domain**.

---

### 1. Evaluation Setup

The comparison is performed on a fixed $\theta$‑slice:

- $\theta \in [0, 2\pi)$ sampled at 1024 points  
- $\rho_s = 0.6R$  
- $\phi_s = 1.0$  

This ensures high spectral resolution and reproducibility.

---

### 2. Spectral Metrics

For each field (E and H), the evaluation computes:

#### **1. L2 norm of FFT difference**

$$
\|F_{\text{phys}} - F_{\text{sur}}\|_2
$$

Measures overall spectral discrepancy.

#### **2. Relative spectral error**

$$
\frac{\|F_{\text{phys}} - F_{\text{sur}}\|_2}{\|F_{\text{phys}}\|_2 + 10^{-12}}
$$

Normalizes the error by the energy of the true spectrum.

#### **3. Spectral centroid difference**

The spectral centroid is the frequency‑weighted average:

$$
C = \frac{\sum |k|\,|F[k]|}{\sum |F[k]|}
$$

The evaluation reports:

$$
|C_{\text{phys}} - C_{\text{sur}}|
$$

This measures how the surrogate shifts energy across frequencies.

#### **4. High‑frequency energy ratio**

Let $k_{\max}$ be the maximum frequency index.  
Define the high‑frequency region as:

$$
|k| > 0.25\,k_{\max}
$$

The metric is:

$$
\frac{\sum_{|k|>0.25k_{\max}} |F_{\text{sur}}[k]|}
     {\sum_{|k|>0.25k_{\max}} |F_{\text{phys}}[k]| + 10^{-12}}
$$

This measures whether the surrogate over‑ or under‑estimates high‑frequency content.

---

### 3. Running the Evaluation

The evaluation function is:

```python
from evaluation.surrogates.spectral import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance (ignored here)

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```

### 4. Returned Result Format

The evaluation returns:
```
{
    "module": "spectral",
    "status": "passed" | "failed",
    "metrics": {
        "E_fft_l2": ...,
        "E_fft_rel": ...,
        "E_centroid_diff": ...,
        "E_highfreq_ratio": ...,
        "H_fft_l2": ...,
        "H_fft_rel": ...,
        "H_centroid_diff": ...,
        "H_highfreq_ratio": ...
    }
}
```
The `"status"` is `"failed"` only if any metric is NaN or infinite.

### 5. Example Output

A typical successful evaluation might look like:
```
{
    "module": "spectral",
    "status": "passed",
    "metrics": {
        "E_fft_l2": 0.021,
        "E_fft_rel": 0.008,
        "E_centroid_diff": 0.003,
        "E_highfreq_ratio": 0.94,
        "H_fft_l2": 0.019,
        "H_fft_rel": 0.007,
        "H_centroid_diff": 0.002,
        "H_highfreq_ratio": 0.96
    }
}
```
### Summary

In this tutorial you learned how to:

-   evaluate spectral fidelity of surrogate forward models
-   compare Fourier spectra of $E_\text{surf}$ and $H_\text{surf}$
-   interpret L2, relative, centroid, and high‑frequency metrics
-   assess whether the surrogate preserves modal structure and frequency content

Spectral evaluation is essential for understanding how well the surrogate captures the underlying physics beyond pointwise accuracy.

## Tutorial 11 — Timing Benchmark Evaluation

This evaluation measures the execution time of the forward operator for:

- `PhysicsTM`
- `SurrogateEM`
- `SurrogateWrapper`

The benchmark quantifies:

- average runtime per forward call (milliseconds)
- speedup factors relative to PhysicsTM

This is a **micro‑benchmark**: it measures per‑call latency, not throughput or
batch performance. It is useful for understanding the computational benefits of
using surrogate models in real‑time or iterative algorithms.

---

### 1. Benchmark Method

The benchmark repeatedly evaluates:

$$
E_{\text{surf}}(\rho_s, \phi_s, \theta)
$$

at a single point, using:

- $\rho_s = 0.6R$
- $\phi_s = 1.0$
- $\theta = 0.7$

Each model is evaluated **N = 2000** times, and the average time per call is
computed:
```python
avg_time_ms = (end - start) * 1000 / N
```

Only `Esurf` is benchmarked because:

- `Hsurf` has similar computational cost  
- speedup factors remain the same  


### 2. Running the Evaluation

The evaluation function is:

```python
from evaluation.surrogates.timing import evaluate
```
You must provide:

-   a `PhysicsTM` instance
-   a trained `SurrogateEM` model
-   a `SurrogateWrapper` instance

Example:
```python
from inverse_source_em.physics.physics_tm import PhysicsTM
from inverse_source_em.surrogate import SurrogateEM, SurrogateWrapper

phys = PhysicsTM()
sur  = SurrogateEM.load("models/surrogate_Esurf.pth")
wrap = SurrogateWrapper(sur)

results = evaluate(phys, sur, wrap)
print(results)
```
### 3. Returned Metrics

The evaluation returns:

-   `phys_time_ms`: average PhysicsTM runtime per call
-   `sur_time_ms`: average SurrogateEM runtime per call
-   `wrap_time_ms`: average SurrogateWrapper runtime per call
-   `sur_speedup`: PhysicsTM time divided by SurrogateEM time
-   `wrap_speedup`: PhysicsTM time divided by SurrogateWrapper time

Returned structure:
The `"status"` is `"failed"` only if any metric is NaN or infinite.

### 4. Example Output

A typical successful benchmark might look like:
```{
    "module": "timing",
    "status": "passed",
    "metrics": {
        "phys_time_ms": 0.420,
        "sur_time_ms":  0.0031,
        "wrap_time_ms": 0.0038,
        "sur_speedup":  135.4,
        "wrap_speedup": 110.2
    }
}
```
This means:

-   SurrogateEM is ~135× faster than PhysicsTM
    
-   SurrogateWrapper is slightly slower than SurrogateEM due to interface overhead
    

### Summary

In this tutorial you learned how to:

-   benchmark the runtime of PhysicsTM and surrogate models
-   compute average per‑call latency
-   measure speedup factors
-   interpret performance differences between SurrogateEM and SurrogateWrapper

Timing evaluation demonstrates the practical computational advantage of surrogate models, especially in iterative inverse problems or real‑time applications.

## Tutorial 12 — Unified Evaluation Runner

This tutorial introduces the unified evaluation runner, which executes **all**
surrogate evaluation modules in a single pass. It is the recommended entry point
for full surrogate validation, regression testing, and automated CI workflows.

The runner:

1. loads all forward models  
2. executes each evaluation module in sequence  
3. collects their outputs  
4. aggregates everything into a single result dictionary  

This provides a complete diagnostic snapshot of surrogate performance across:

- API consistency  
- broadcasting  
- periodicity  
- rotation invariance  
- Maxwell consistency  
- spatial error maps  
- interpolation accuracy  
- spectral fidelity  
- timing benchmarks  

---

### 1. Models Loaded by the Runner

The unified runner loads three forward models:

- `PhysicsTM` — analytical reference  
- `SurrogateEM` — neural surrogate for $E_{\text{surf}}$ and $H_{\text{surf}}$  
- `SurrogateWrapper` — API‑compatible adapter around the surrogate  

Surrogate weights are loaded from:

```
models/surrogate_Esurf.pth
models/surrogate_Hsurf.pth
```
unless a custom `models_path` is provided.


### 2. Running All Evaluation Modules

The runner imports and executes all modules:
- api_tests
- broadcasting
- periodicity
- rotation
- maxwell
- error_maps
- interpolation
- spectral
- timing

Each module returns a standardized dictionary:
```
{
	"module": "<name>", 
	"status": "passed" | "failed", 
	"metrics": {...} 
}
```
The runner stores these under:

`results[name] = module_output`

### 3. Aggregated Output Format

The final output has the form:
```json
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

The `"overall_status"` is `"failed"` if **any** module reports failure.


### 4. Running the Unified Evaluation

From the project root:

```python
from evaluation.surrogates.run_all import run_all

out = run_all(models_path="models")
print(out["overall_status"])
```
Or directly from the command line:
```bash
python -m evaluation.surrogates.run_all
```
Example console output:
```
=== Surrogate Evaluation Summary ===

Overall status: passed

[api_tests] status: passed
[broadcasting] status: passed
[periodicity] status: passed
[rotation] status: passed
[maxwell] status: passed
[error_maps] status: passed
[interpolation] status: passed
[spectral] status: passed
[timing] status: passed
```
### 5. Why This Runner Matters

The unified runner provides:

-   **Reproducibility** — all tests run with consistent model loading
-   **Coverage** — every physical and numerical property is evaluated
-   **Automation** — ideal for CI pipelines and regression testing
-   **Single‑point reporting** — one dictionary summarizing everything
    

It is the canonical way to validate surrogate models before publication, release, or integration into downstream pipelines.

### Summary

In this tutorial you learned how to:

-   run the full surrogate evaluation suite
-   interpret the aggregated results
-   understand the structure of the unified output
-   use the runner for automated regression testing

This completes the full evaluation pipeline and closes the surrogate tutorial series.
