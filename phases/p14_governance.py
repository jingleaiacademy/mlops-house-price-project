"""Phase 14 - Governance: who approved which model, trained on which data, from which code?"""
from mlflow import MlflowClient
from common import REPORTS, MODEL_NAME, TARGET_MAPE, banner
import model

banner(14, "Governance")
model.setup_mlflow()
client = MlflowClient()
champ = client.get_model_version_by_alias(MODEL_NAME, "champion").version
rows = []
for v in sorted(client.search_model_versions(f"name='{MODEL_NAME}'"), key=lambda x: int(x.version)):
    t = v.tags
    run = client.get_run(v.run_id)
    rows.append((f"v{v.version}" + ("  <- LIVE" if v.version == champ else ""), t.get("status", "-"),
                 t.get("test_mape", "-") + "%", t.get("approved_by", "-"), t.get("data_file", "-"),
                 t.get("data_sha256", "-"), t.get("git_commit", "-"), run.info.run_name))
hdr = ("version", "status", "test error", "approved by", "data", "data sha", "code commit", "run")
w = [max(len(str(r[i])) for r in rows + [hdr]) for i in range(len(hdr))]
for r in [hdr] + rows:
    print("  ".join(str(c).ljust(w[i]) for i, c in enumerate(r)))

card = ["# Model card: house-price-model", "",
        f"Purpose: instant fair price for a house (see project.yaml). Target: error <= {TARGET_MAPE:g}%.",
        "Inputs: size_sqft, bedrooms, age_years. Not used: location (kept for fairness review).", "",
        "| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
(REPORTS / "MODEL_CARD.md").write_text("\n".join(card) + "\n")
print("\naudit trail -> reports/MODEL_CARD.md  (every version traceable to its data, code and approver)")
