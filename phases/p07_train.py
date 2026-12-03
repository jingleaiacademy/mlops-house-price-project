"""Phase 7 - Model Training: feed 8,000 past sales, let it guess-check-adjust, log everything."""
from common import DATA, REPORTS, banner
import model

banner(7, "Model Training")
run_id, m, weights, train_mape, rows = model.train(DATA / "features.csv", "v1-initial")
print(f"trained on {rows:,} sales")
print("learned formula:")
print(f"  price = ${weights['size_sqft']:,.0f} x size + ${weights['bedrooms']:,.0f} x beds "
      f"{weights['age_years']:+,.0f} x age + ${m.intercept_:,.0f}")
print(f"train error (MAPE): {train_mape:.1f}%")
print(f"MLflow run id: {run_id}  -> open the MLflow UI (make ui) to see params, metrics, model")
(REPORTS / "last_run_id.txt").write_text(run_id)
