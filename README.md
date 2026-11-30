<p align="center"><img src="assets/banner.png" alt="healthrisk-ml banner" width="100%"></p>

<h1 align="center">healthrisk-ml</h1>

<p align="center"><strong>Calibrated probabilities, checked by group.</strong></p>

<p align="center">
  <img src="https://github.com/vivekghodekar001/healthrisk-ml/actions/workflows/ci.yml/badge.svg" alt="CI">
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
  <a href="https://healthrisk-ml.vercel.app"><img src="https://img.shields.io/badge/live-demo-brightgreen" alt="Live demo"></a>
</p>

<p align="center">🚀 <strong>Live demo:</strong> <a href="https://healthrisk-ml.vercel.app">https://healthrisk-ml.vercel.app</a></p>

healthrisk-ml trains a calibrated logistic-regression model on the real UCI Heart Disease (Cleveland) dataset — 297 complete patient records — and reports discrimination, calibration, and per-group error slices. It is an educational ML benchmark, **not medical advice**.

## Dataset

**UCI Heart Disease (Cleveland)** — Real clinical records for 303 patients (297 complete); educational benchmark only, not medical advice. Source: https://archive.ics.uci.edu/dataset/45/heart+disease

## Results (measured on held-out real data)

| Metric | Value |
| --- | --- |
| ROC-AUC | 0.8983 |
| Brier score | 0.1289 |
| Accuracy @ 0.5 | 0.8444 |
| Test patients | 90 |
| Female TPR / FPR | 0.5455 / 0.0 |
| Male TPR / FPR | 0.8387 / 0.1667 |

## Features

- Sigmoid-calibrated probabilities
- Calibration curve + Brier score
- Sex and age subgroup slices
- Interactive threshold explorer on real test predictions

## Quickstart

```bash
git clone https://github.com/vivekghodekar001/healthrisk-ml.git
cd healthrisk-ml
pip install -r requirements.txt pytest
python -m pytest -q
PYTHONPATH=src python scripts/run_demo.py
```

## Limitations

Small single-site 1980s dataset; results do not generalize to modern populations and must never be used for diagnosis or treatment decisions.

---
<p align="right"><sub>Trained and tested on a real public dataset · metrics measured on held-out data</sub></p>
