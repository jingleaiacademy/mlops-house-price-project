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
def project():
    return yaml.safe_load((ROOT / "project.yaml").read_text())

# The targets agreed in Phase 1. Read from project.yaml, never typed into the code.
_SC = project()["success_criteria"]
TARGET_MAPE = float(_SC["max_error_pct"])                 # Phase 9 + 12 release gate, CI test
RETRAIN_ABOVE_MAPE = float(_SC["retrain_above_error_pct"])  # Phase 11 alert
MAX_LATENCY_MS = float(_SC["max_latency_ms"])             # API speed test

def banner(n, title):
    print(f"\n=== Phase {n}: {title} ===")
