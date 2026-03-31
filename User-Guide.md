# User Guide

This guide provides practical, step-by-step instructions for using the **inverse-source-em** framework.  
Είναι η βασική σελίδα για κάθε χρήστη που θέλει να δουλέψει με τα pipelines, τα datasets, τα pretrained models και τα evaluation suites.

---

# 📘 1. Overview  

The project consists of five main components:

1. **Surrogate EM model**  
   Canonical forward solver used by all pipelines.

2. **Classification pipeline**  
   Predicts the number of active sources (1–5).

3. **Regression pipelines**  
   Inverse localization for 1, 2, and 3 sources.

4. **Dataset generation**  
   Physics-informed sampling and reproducible dataset creation.

5. **Evaluation suites**  
   Unified benchmarking for accuracy, robustness, and timing.

---

# ⚙️ 2. Surrogate Model  

The surrogate EM model is the foundation of the entire framework.

## Load the surrogate  

```python
from inverse_source_em.surrogate import SurrogateEM

model = SurrogateEM.load_default()
output = model(field_input)
```

---


# 🔢 3. Classification Pipeline (1–5 sources)  
The classification model predicts how many sources are active.

## Load pretrained classifier  

```python
from inverse_source_em.training.classification_model import SourceCountResNet1D
import torch

x = torch.randn(1, 1, 256)
pred = model(x)
print(pred)
```
Output is a probability distribution over classes `{1,2,3,4,5}`.

---



# 🎯 4. Regression Pipelines  
Each regression model predicts the coordinates of the active sources.

---


## 4.1 One-source regression  

```python
from inverse_source_em.training.model_1src import Regression1SrcNet

model = Regression1SrcNet.load_pretrained()
coords = model(x)
```
Returns a single pair `(r, phi)`.

---


## 4.2 Two-source regression  

```python
from inverse_source_em.training.model_2src import Regression2SrcNet

model = Regression2SrcNet.load_pretrained()
coords = model(x)
```
Returns two unordered coordinate pairs.

---


## 4.3 Three-source regression  

```python
from inverse_source_em.training.model_3src import Regression3SrcNet

model = Regression3SrcNet.load_pretrained()
coords = model(x)
```
Returns three canonically ordered coordinate pairs.

---

# 📊 5. Evaluation Suites  
Each pipeline includes a complete evaluation suite with:

- accuracy metrics
- coordinate error tables
- noise robustness
- timing benchmarks
- unified run_all entrypoint

---

## 5.1 Run 3-source evaluation  

```bash
python -m evaluation.regression_3src.run_all
```

## 5.2 Run classification evaluation  

```bash
python -m evaluation.classification.run_all
```
All evaluation scripts are fully reproducible.

---

# 🧱 6. Dataset Generation  
The project includes dataset generator scripts for each pipeline.

---

## 6.1 Generate 3-source dataset  

```bash
python scripts/make_3src_dataset.py
```

## 6.2 Generate classification dataset  

```bash
python scripts/make_classification_dataset.py
```

Datasets are stored under:  

- `data/`

    - `classification/`

    - `regression_1src/`

    - `regression_2src/`

    - `regression_3src/`

    - `surrogate/`

---

# 🏋️ 7. Training Models  
Each pipeline includes a training script.

---

## 7.1 Train 3-source regression model  

```bash
python scripts/train_3src_model.py
```

## 7.2 Train classifier  

```bash
python scripts/train_classification_model.py
```

Training is deterministic and uses the canonical surrogate.

---

# 🧭 8. Recommended Workflow  

1. Generate or download datasets  
2. Run the surrogate to verify environment  
3. Use the classifier to determine source count  
4. Run the appropriate regression model  
5. Evaluate performance using the evaluation suite  
6. Retrain models if needed  