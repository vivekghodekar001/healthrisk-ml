import json, sys
sys.path.insert(0, "src")
from healthrisk.core import evaluate
print(json.dumps({"synthetic_health_risk_evaluation": evaluate()}, indent=2))
