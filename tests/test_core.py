import numpy as np
from healthrisk.core import parse_heart, train_and_evaluate

def test_parse_drops_missing():
    text = "63,1,1,145,233,1,2,150,0,2.3,3,0,6,0\n67,1,4,160,286,0,2,108,1,1.5,2,3,3,2\n62,0,4,140,268,0,2,160,0,3.6,3,?,3,1"
    X, y = parse_heart(text)
    assert X.shape == (2, 13) and list(y) == [0, 1]

def test_train_and_evaluate_metrics():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (300, 13)); X[:, 1] = rng.integers(0, 2, 300)
    y = (X[:, 0] + X[:, 2] > 0).astype(int)
    m = train_and_evaluate(X, y)
    assert m["auc"] > 0.8 and 0 <= m["brier"] <= 1 and "female" in m["slices"]
