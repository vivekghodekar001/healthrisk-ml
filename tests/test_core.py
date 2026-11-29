import numpy as np
from healthrisk.core import make_synthetic_health, evaluate

def test_synthetic_shapes():
    X, y, g = make_synthetic_health(n=100)
    assert X.shape == (100, 4) and set(y) <= {0, 1} and set(g) <= {0, 1}

def test_evaluate_outputs():
    res = evaluate()
    assert 0.5 < res["roc_auc"] <= 1.0
    assert set(res["fairness_slices"]) == {"group_0", "group_1"}
    assert "synthetic" in res["data"]
