"""Phase 8 - Package & Register: the trained model becomes a versioned file in the registry.
Like pushing app.jar to Nexus. Status: candidate (not tested, not live)."""
import mlflow
from mlflow import MlflowClient
from common import REPORTS, MODEL_NAME, banner
import model

banner(8, "Package & Register")
model.setup_mlflow()
run_id = (REPORTS / "last_run_id.txt").read_text().strip()
mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
client = MlflowClient()
client.set_model_version_tag(MODEL_NAME, mv.version, "status", "candidate")
run = client.get_run(run_id)
for k in ("data_sha256", "git_commit", "data_file"):
    client.set_model_version_tag(MODEL_NAME, mv.version, k, run.data.params[k])
print(f"registered {MODEL_NAME} version v{mv.version}  status: candidate")
print(f"  trained on data {run.data.params['data_file']} (sha {run.data.params['data_sha256']}), "
      f"code commit {run.data.params['git_commit']}")
(REPORTS / "candidate_version.txt").write_text(str(mv.version))
