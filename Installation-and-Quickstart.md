# Installation & Quickstart

This page provides a clean, minimal guide for installing **inverse-source-em** and running the core pipelines (surrogate, classification, regression, evaluation suites).

---

## 📦 1. Installation

### Option A — Install directly from GitHub

```bash
pip install git+https://github.com/th0ma/inverse-source-em.git
```

### Option B — Local installation (editable mode)

```bash
git clone https://github.com/th0ma/inverse-source-em.git
cd inverse-source-em
pip install -e .
```

---

## 🧪 2. Quickstart: Running the Surrogate Model

```python
from inverse_source_em.surrogate import SurrogateEM

model = SurrogateEM.load_default()
output = model(field_input)
```

---

## 🔍 3. Quickstart: Classification (1–5 sources)

```python
from inverse_source_em.training.classification_model import SourceCountResNet1D
import torch

model = SourceCountResNet1D.load_pretrained()
x = torch.randn(1, 1, 256)
pred = model(x)
print(pred)
```

---

## 🎯 4. Quickstart: Regression Pipelines

### 1-source regression

```python
from inverse_source_em.training.model_1src import Regression1SrcNet

model = Regression1SrcNet.load_pretrained()
coords = model(x)
```

### 2-source regression

```python
from inverse_source_em.training.model_2src import Regression2SrcNet

model = Regression2SrcNet.load_pretrained()
coords = model(x)
```

### 3-source regression

```python
from inverse_source_em.training.model_3src import Regression3SrcNet

model = Regression3SrcNet.load_pretrained()
coords = model(x)
```

---

## 📊 5. Running Evaluation Suites

### 3-source regression evaluation

```bash
python -m evaluation.regression_3src.run_all
```

### Classification evaluation

```bash
python -m evaluation.classification.run_all
```

---

## 🧱 6. Dataset Generation

### Generate 3-source dataset

```bash
python scripts/make_3src_dataset.py
```

### Generate classification dataset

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

## 🏋️ 7. Training Models

### Train 3-source regression model

```bash
python scripts/train_3src_model.py
```

### Train classifier

```bash
python scripts/train_classification_model.py
```

---

## 🎉 You’re Ready

You now have everything needed to:
- run the surrogate EM model,
- classify the number of sources,
- perform inverse localization for 1, 2, or 3 sources,
- generate datasets,
- train models,
- run evaluation suites.

Continue with the **User Guide** for more details.
