<table align="center"><tr><td><img src="assets/logo.webp" alt="healthrisk-ml logo" width="96"></td><td>

# healthrisk-ml

**Calibrated probabilities, checked by group.**

</td></tr></table>

<p align="center"><img src="assets/banner.png" alt="healthrisk-ml banner" width="100%"></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/healthrisk-ml/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://healthrisk-ml.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://healthrisk-ml.vercel.app">https://healthrisk-ml.vercel.app</a></p>

## Overview

A calibrated logistic-regression benchmark on the UCI Heart Disease dataset (297 real patients). Beyond ROC-AUC, the project reports Brier score, calibration bins and subgroup performance by sex and age — the checks a responsible ML engineer runs before trusting a probability.

## Highlights

- ROC-AUC 0.9003, Brier 0.1273 (held-out)
- Sigmoid-calibrated probabilities
- Subgroup slices by sex and age
- Threshold explorer + ROC curve in the demo
- Input-first: type patient values into labeled input boxes (no sliders)

## Architecture

```mermaid
flowchart LR
  A[13 clinical features] --> B[Logistic regression]
  B --> C[Sigmoid calibration]
  C --> D[Probability]
  D --> E[Threshold + subgroup checks]
```

## Dataset

| Field | Value |
| --- | --- |
| Name | UCI Heart Disease (Cleveland) |
| Source | https://archive.ics.uci.edu/dataset/45/heart+disease |
| Size | 297 |
| Notes | Real clinical records for 303 patients (297 complete); educational benchmark only, not medical advice. |

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.9003 |
| Brier score | 0.1273 |
| Accuracy @0.5 | 0.8333 |
| Test patients | 90 |

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/healthrisk-ml.git
cd healthrisk-ml
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage

```python
from healthrisk.core import load_heart_disease, train_model
X, y = load_heart_disease()
model, metrics = train_model(X, y)
print(metrics)
```

## Project structure

```text
healthrisk-ml/
├── src/healthrisk/        # core logic (dataset loaders, models, evaluation)
├── scripts/run_demo.py    # end-to-end demo on the real dataset
├── tests/test_core.py     # offline unit tests (no network)
├── index.html             # live interactive demo
├── assets/                # logo + banner
└── Dockerfile             # containerized run
```

## Design

The live demo uses a **Minimal clinical glass dashboard** interface: a compact tabbed app shell (tool first, results and methods one tap away) so the working tool fits the viewport with minimal scrolling.

## Limitations

Educational benchmark on a small 1980s single-site cohort. Not medical advice and not validated for clinical use.

## Roadmap

- Expand automated tests around edge cases
- Add dataset versioning notes when upstream data changes
- Benchmark against one additional baseline

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
