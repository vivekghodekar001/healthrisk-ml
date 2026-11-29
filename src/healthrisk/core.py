import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
from sklearn.model_selection import train_test_split

# SYNTHETIC data only. This project is an ML methods demo, NOT medical advice.
def make_synthetic_health(n=1200, seed=9):
    rng = np.random.default_rng(seed)
    age = rng.normal(50, 14, n)
    bmi = rng.normal(27, 5, n)
    systolic = 110 + 0.4 * (age - 50) + rng.normal(0, 12, n)
    glucose = rng.normal(105, 22, n)
    group = rng.integers(0, 2, n)  # synthetic subgroup id for fairness slices
    logit = -2.2 + 0.06 * (age - 50) + 0.11 * (bmi - 27) + 0.025 * (systolic - 110) + 0.02 * (glucose - 105)
    p = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < p).astype(int)
    X = np.column_stack([age, bmi, systolic, glucose])
    return X, y, group

def slice_metrics(y, pred, group):
    out = {}
    for g in sorted(set(group.tolist())):
        m = group == g
        tp = int(((pred == 1) & (y == 1) & m).sum()); fn = int(((pred == 0) & (y == 1) & m).sum())
        fp = int(((pred == 1) & (y == 0) & m).sum()); tn = int(((pred == 0) & (y == 0) & m).sum())
        out[f"group_{g}"] = {
            "n": int(m.sum()), "accuracy": round(float(accuracy_score(y[m], pred[m])), 4),
            "tpr": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0}
    return out

def evaluate(seed=9):
    X, y, group = make_synthetic_health(seed=seed)
    Xtr, Xte, ytr, yte, gtr, gte = train_test_split(X, y, group, test_size=0.25,
                                                    random_state=seed, stratify=y)
    base = LogisticRegression(max_iter=1000)
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3).fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)
    frac_pos, mean_pred = calibration_curve(yte, proba, n_bins=5)
    return {"data": "synthetic (not medical advice)",
            "roc_auc": round(float(roc_auc_score(yte, proba)), 4),
            "brier_score": round(float(brier_score_loss(yte, proba)), 4),
            "accuracy": round(float(accuracy_score(yte, pred)), 4),
            "calibration_curve": {"mean_predicted": [round(float(v), 3) for v in mean_pred],
                                  "fraction_positive": [round(float(v), 3) for v in frac_pos]},
            "fairness_slices": slice_metrics(yte, pred, gte),
            "n_test": int(len(yte))}
