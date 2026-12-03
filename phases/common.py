"""Shared settings for every phase."""
from pathlib import Path
import os, yaml, logging, warnings
warnings.filterwarnings("ignore")
for name in ("mlflow", "alembic", "urllib3"):
    logging.getLogger(name).setLevel(logging.ERROR)
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "ERROR")
logging.disable(logging.INFO)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
EXPERIMENT = "house-price"
MODEL_NAME = "house-price-model"
FEATURES = ["size_sqft", "bedrooms", "age_years"]
TARGET = "sold_price"
CURRENT_YEAR = 2026
TARGET_MAPE = 5.0          # from project.yaml: within 5% of the real price

def project():
    return yaml.safe_load((ROOT / "project.yaml").read_text())

def banner(n, title):
    print(f"\n=== Phase {n}: {title} ===")
