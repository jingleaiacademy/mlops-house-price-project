"""Phase 10 - Deployment (step 1): pull the APPROVED model from the registry into the service folder.
The backend never trains anything. It only loads the approved file, like deploying a tested artifact."""
import json, joblib, mlflow
from mlflow import MlflowClient
from common import ROOT, MODEL_NAME, banner
import model

banner(10, "Deployment")
model.setup_mlflow()
client = MlflowClient()
mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
m = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@champion")
out = ROOT / "serving" / "model"
out.mkdir(exist_ok=True)
joblib.dump(m, out / "model.joblib")
(out / "model_info.json").write_text(json.dumps({"name": MODEL_NAME, "version": mv.version,
                                                 "approved_by": mv.tags.get("approved_by")}))
print(f"pulled {MODEL_NAME} v{mv.version} (champion) -> serving/model/model.joblib")
print("next: docker build -t house-price-api serving/  &&  docker run -p 8000:8000 house-price-api")
