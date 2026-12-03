"""Phase 6 - Model Development: the code a developer writes. The DATA writes the numbers.

Used by Phase 7 (first training) and Phase 12 (retraining): same code, new data."""
import hashlib, subprocess, time
import numpy as np, pandas as pd
import mlflow
from mlflow.models import infer_signature
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from common import MLFLOW_URI, EXPERIMENT, ROOT, FEATURES, TARGET

def build_model():
    # Our choice: linear regression = "find the best straight line". Simple and explainable.
    return LinearRegression()

def mape(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred) / y_true) * 100)

def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]

def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "no-git"

def split(df):
    return train_test_split(df, test_size=0.2, random_state=42)   # 80% learn, 20% kept aside to test

def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)

def train(data_path, run_name):
    setup_mlflow()
    df = pd.read_csv(data_path)
    train_df, test_df = split(df)
    test_df.to_csv(ROOT / "data" / f"test_{run_name}.csv", index=False)
    with mlflow.start_run(run_name=run_name) as run:
        model = build_model()
        t0 = time.time()
        model.fit(train_df[FEATURES], train_df[TARGET])            # <- learning happens here
        pred = model.predict(train_df[FEATURES])
        weights = dict(zip(FEATURES, model.coef_.round(0)))
        mlflow.log_params({"algorithm": "LinearRegression", "features": ",".join(FEATURES),
                           "train_rows": len(train_df), "test_rows": len(test_df),
                           "data_file": str(data_path.relative_to(ROOT)), "data_sha256": file_sha(data_path),
                           "git_commit": git_commit()})
        mlflow.log_metrics({"train_mape": mape(train_df[TARGET], pred), "train_seconds": time.time() - t0,
                            **{f"weight_{k}": float(v) for k, v in weights.items()},
                            "weight_base": float(round(model.intercept_, 0))})
        mlflow.sklearn.log_model(model, name="model",
                                 signature=infer_signature(train_df[FEATURES], pred),
                                 input_example=train_df[FEATURES].head(2))
        return run.info.run_id, model, weights, mape(train_df[TARGET], pred), len(train_df)
