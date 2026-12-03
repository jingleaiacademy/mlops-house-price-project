"""Phase 12 - Retraining: the world moved, so the model moves with it.
SAME code (model.py), LATEST data -> v2. Register, test, compare, promote. Then the loop starts again."""
import os, mlflow, pandas as pd
from mlflow import MlflowClient
from common import DATA, ROOT, REPORTS, MODEL_NAME, FEATURES, TARGET, TARGET_MAPE, CURRENT_YEAR, banner
import model

banner(12, "Retraining")
alert = REPORTS / "ALERT_retrain_needed.txt"
print("trigger:", alert.read_text().strip() if alert.exists() else "manual / scheduled")

# Latest sales become the new training data (same features, same cleaning)
new = pd.read_csv(DATA / "new" / "sales_3_months_later.csv")
new["age_years"] = CURRENT_YEAR - new["year_built"]
latest = DATA / "features_latest.csv"
new.to_csv(latest, index=False)

model.setup_mlflow()
client = MlflowClient()
old_v = client.get_model_version_by_alias(MODEL_NAME, "champion").version
run_id, m, weights, _, rows = model.train(latest, "v2-retrain")
mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
for k, v in {"status": "candidate", "data_file": "data/features_latest.csv",
             "data_sha256": model.file_sha(latest), "git_commit": model.git_commit(),
             "trigger": f"monitoring alert: live MAPE above {TARGET_MAPE:g}%"}.items():
    client.set_model_version_tag(MODEL_NAME, mv.version, k, v)
print(f"retrained on {rows:,} latest sales -> registered v{mv.version} (candidate)")
print(f"price per sq ft: v{old_v} learned ~$199  ->  v{mv.version} learned ${weights['size_sqft']:,.0f}")

# Test BOTH models on the same unseen, recent houses
test = pd.read_csv(ROOT / "data" / "test_v2-retrain.csv")
old = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{old_v}")
e_old = model.mape(test[TARGET], old.predict(test[FEATURES]))
e_new = model.mape(test[TARGET], m.predict(test[FEATURES]))
print(f"error on {len(test):,} recent unseen houses:  v{old_v} = {e_old:.1f}%   v{mv.version} = {e_new:.1f}%")
client.set_model_version_tag(MODEL_NAME, mv.version, "test_mape", f"{e_new:.2f}")

if e_new <= TARGET_MAPE and e_new < e_old:
    approver = os.getenv("APPROVER", "Nageswara Rao P")
    client.set_model_version_tag(MODEL_NAME, mv.version, "status", "approved")
    client.set_model_version_tag(MODEL_NAME, mv.version, "approved_by", approver)
    client.set_model_version_tag(MODEL_NAME, old_v, "status", "retired")
    client.set_registered_model_alias(MODEL_NAME, "champion", mv.version)
    same = pd.DataFrame([{"size_sqft": 1800, "bedrooms": 3, "age_years": 10}])
    print(f"PROMOTED: champion v{old_v} -> v{mv.version}. Same 1,800 sq ft house now: ${m.predict(same)[0]:,.0f}")
    print("next: make phase10 to redeploy, or let the CI/CD pipeline do it (Phase 13)")
    alert.unlink(missing_ok=True)
else:
    print(f"NOT promoted: v{mv.version} stays a candidate, v{old_v} keeps serving.")
