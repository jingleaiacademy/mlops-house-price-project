"""Phase 9 - Evaluate & Approve: test the candidate on houses it has NEVER seen.
Pass the target -> approved (alias 'champion'). Fail -> stays candidate. Like a release gate."""
import os, sys, mlflow, pandas as pd
from mlflow import MlflowClient
from common import ROOT, REPORTS, MODEL_NAME, FEATURES, TARGET, TARGET_MAPE, banner
import model

banner(9, "Evaluate & Approve")
model.setup_mlflow()
client = MlflowClient()
version = (REPORTS / "candidate_version.txt").read_text().strip()
run_name = client.get_run(client.get_model_version(MODEL_NAME, version).run_id).info.run_name
test = pd.read_csv(ROOT / "data" / f"test_{run_name}.csv")
m = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
test["predicted"] = m.predict(test[FEATURES]).round(-3)
err = model.mape(test[TARGET], test["predicted"])
show = test.head(3)[["size_sqft", "bedrooms", "age_years", "predicted", TARGET]]
print(show.to_string(index=False))
print(f"\naverage error on {len(test):,} unseen houses: {err:.1f}%   target: <= {TARGET_MAPE:g}% (project.yaml)")
client.set_model_version_tag(MODEL_NAME, version, "test_mape", f"{err:.2f}")
if err <= TARGET_MAPE:
    approver = os.getenv("APPROVER", "Nageswara Rao P")
    client.set_model_version_tag(MODEL_NAME, version, "status", "approved")
    client.set_model_version_tag(MODEL_NAME, version, "approved_by", approver)
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    print(f"PASS -> v{version} approved by {approver}, alias 'champion' now points to v{version}")
else:
    print(f"FAIL -> {err:.1f}% is above the {TARGET_MAPE:g}% target. v{version} stays a candidate. Retrain or fix the data.")
    sys.exit(1)
