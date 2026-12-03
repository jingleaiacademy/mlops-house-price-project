"""Phase 11 - Monitoring: 3 months later. Is the model still right? (No code changed. The world did.)"""
import json, pandas as pd, mlflow
from mlflow import MlflowClient
from evidently import Report
from evidently.presets import DataDriftPreset
from common import DATA, REPORTS, MODEL_NAME, FEATURES, TARGET, RETRAIN_ABOVE_MAPE, CURRENT_YEAR, banner
import model

banner(11, "Monitoring")
model.setup_mlflow()
champ = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
m = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")

ref = pd.read_csv(DATA / "features.csv")                           # what the model learned from
new = pd.read_csv(DATA / "new" / "sales_3_months_later.csv")       # real sales, 3 months later
new["age_years"] = CURRENT_YEAR - new["year_built"]

# 1) Accuracy: compare yesterday's predictions with what houses really sold for
new["predicted"] = m.predict(new[FEATURES])
live_err = model.mape(new[TARGET], new["predicted"])
same = pd.DataFrame([{"size_sqft": 1800, "bedrooms": 3, "age_years": 10}])
print(f"model in production: v{champ.version}")
print(f"same 1,800 sq ft house -> model still says ${m.predict(same)[0]:,.0f}")
print(f"live error on {len(new):,} new sales: {live_err:.1f}%   (target <= {RETRAIN_ABOVE_MAPE:g}%)")

# 2) Drift: has the input data itself changed? (Evidently compares the two datasets)
cols = FEATURES + [TARGET]
snap = Report([DataDriftPreset()]).run(reference_data=ref[cols], current_data=new[cols])
snap.save_html(str(REPORTS / "drift_report.html"))
metrics = json.loads(snap.json())["metrics"]
def is_drift(x):  # p-value tests drift when BELOW threshold; distance tests when ABOVE
    c = x["config"]
    return x["value"] < c["threshold"] if "p_value" in c["method"] else x["value"] > c["threshold"]
drifted = [x["config"]["column"] for x in metrics
           if x["config"]["type"].endswith("ValueDrift") and is_drift(x)]
print(f"columns that drifted: {len(drifted)} of {len(cols)} {drifted} -> reports/drift_report.html")

if live_err > RETRAIN_ABOVE_MAPE:
    print("ALERT: model error above target. Trigger retraining (Phase 12).")
    (REPORTS / "ALERT_retrain_needed.txt").write_text(f"live MAPE {live_err:.1f}% > {RETRAIN_ABOVE_MAPE}%\n")
else:
    print("OK: model healthy.")
