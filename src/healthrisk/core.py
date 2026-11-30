"""Calibrated heart-disease risk modeling on the real UCI Heart Disease (Cleveland) dataset.

Educational ML benchmark only — not medical advice and not for diagnosis.
"""
import urllib.request
import numpy as np

HEART_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

def parse_heart(text):
    rows = []
    for line in text.splitlines():
        p = line.split(",")
        if len(p) == 14 and "?" not in p: rows.append([float(v) for v in p])
    data = np.array(rows)
    return data[:, :13], (data[:, 13] > 0).astype(int)

def load_heart_disease():
    req = urllib.request.Request(HEART_URL, headers={"User-Agent": "Mozilla/5.0"})
    return parse_heart(urllib.request.urlopen(req, timeout=120).read().decode())

def train_and_evaluate(X=None, y=None, seed=9):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score
    if X is None: X, y = load_heart_disease()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    cal = CalibratedClassifierCV(LogisticRegression(max_iter=1000, C=0.05), method="sigmoid", cv=3).fit(sc.transform(Xtr), ytr)
    p = cal.predict_proba(sc.transform(Xte))[:, 1]
    def slices(mask):
        yy, pp = yte[mask], (p[mask] >= 0.5).astype(int)
        tp = int(((pp == 1) & (yy == 1)).sum()); fn = int(((pp == 0) & (yy == 1)).sum())
        fp = int(((pp == 1) & (yy == 0)).sum()); tn = int(((pp == 0) & (yy == 0)).sum())
        return {"n": int(mask.sum()), "accuracy": round((tp + tn) / max(1, tp + tn + fp + fn), 4),
                "tpr": round(tp / max(1, tp + fn), 4), "fpr": round(fp / max(1, fp + tn), 4)}
    return {"auc": round(float(roc_auc_score(yte, p)), 4), "brier": round(float(brier_score_loss(yte, p)), 4),
            "accuracy": round(float(accuracy_score(yte, p >= 0.5)), 4), "n_test": int(len(yte)),
            "slices": {"female": slices(Xte[:, 1] == 0), "male": slices(Xte[:, 1] == 1), "age_lt55": slices(Xte[:, 0] < 55), "age_ge55": slices(Xte[:, 0] >= 55)}}
