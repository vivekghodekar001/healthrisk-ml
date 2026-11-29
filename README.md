<p align="center"><img src="assets/banner.png" alt="healthrisk-ml banner" width="100%"></p>

<h1 align="center">healthrisk-ml</h1>
<p align="center"><b>Calibrated risk prediction with fairness slices — a methods demo on fully synthetic data (not medical advice).</b></p>

<p align="center">
  <a href="https://github.com/vivekghodekar001/healthrisk-ml/actions/workflows/ci.yml"><img src="https://github.com/vivekghodekar001/healthrisk-ml/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <a href="https://healthrisk-ml.vercel.app"><img src="https://img.shields.io/badge/demo-live-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <b>Live demo:</b> <a href="https://healthrisk-ml.vercel.app">https://healthrisk-ml.vercel.app</a></p>

## Features
- Synthetic health-style dataset (age, BMI, systolic BP, glucose) with a known generating process
- Probability calibration via `CalibratedClassifierCV` (sigmoid, 3-fold)
- Calibration-curve data, ROC-AUC, and Brier score on a held-out split
- Per-group fairness slices: accuracy, TPR, and FPR for two synthetic subgroups

## Architecture
```text
synthetic cohort ─► train/test split ─► logistic regression + calibration
                                              │
test split ─► ROC-AUC / Brier / calibration curve / group slices (TPR, FPR)
```

## Quickstart
```bash
git clone https://github.com/vivekghodekar001/healthrisk-ml.git
cd healthrisk-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Usage
```python
from healthrisk.core import evaluate
evaluate()  # -> {"roc_auc": ..., "brier_score": ..., "fairness_slices": {...}}
```

## Results (measured)
1,200 synthetic records, 300 held-out test records (seed 9):

| Metric | Value |
|---|---:|
| ROC-AUC | 0.7568 |
| Brier score | 0.1225 |
| Accuracy @ 0.5 | 0.8400 |
| Group 0 (n=155): accuracy / TPR / FPR | 0.8258 / 0.0741 / 0.0156 |
| Group 1 (n=145): accuracy / TPR / FPR | 0.8552 / 0.1667 / 0.0083 |

Calibration curve (mean predicted → fraction positive): 0.095→0.091, 0.281→0.294, 0.455→0.556, 0.705→0.400. Tests: 2 passed.

## Limitations
- Synthetic data with a simple logistic generating process; results say nothing about real patients
- Low TPR at the 0.5 threshold shows why threshold choice and slice analysis matter
- Subgroups are synthetic ids, not real demographic attributes

## Roadmap
- Threshold analysis with equalized-odds trade-off plots
- Isotonic vs. sigmoid calibration comparison
- Decision-curve analysis

## Tech stack
Python, NumPy, scikit-learn, pytest. MIT license.

---

<p align="right"><sub>Demo project · synthetic/bundled data · metrics measured from local runs</sub></p>
