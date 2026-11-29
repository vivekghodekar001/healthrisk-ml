# healthrisk-ml

**Calibrated risk prediction with fairness slices — a methods demo on fully synthetic data (not medical advice).**

> ⚠️ All data in this project is synthetic and generated in code. Nothing here is a medical model, and it must not be used for health decisions.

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
git clone <this-repo-url>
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
