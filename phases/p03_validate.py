"""Phase 3 - Data Validation: automated checks stop bad data BEFORE it reaches the model.
Like a quality gate in CI: bad input fails early."""
import pandas as pd
from common import DATA, REPORTS, banner

banner(3, "Data Validation")
df = pd.read_csv(DATA / "raw" / "house_sales.csv")
size = pd.to_numeric(df["size_sqft"].str.replace(r"[^0-9\-]", "", regex=True), errors="coerce")

checks = {
    "size must be positive":        size <= 0,
    "price (the answer) is missing": df["sold_price"].isna(),
    "bedrooms must be 1-10":        ~df["bedrooms"].between(1, 10),
    "duplicate sale":               df.duplicated(keep="first"),
}
rejected = []
for rule, bad in checks.items():
    n = int(bad.sum())
    print(f"{'FAIL' if n else 'PASS'}  {rule:<32} {n} row(s)")
    if n:
        r = df[bad].copy(); r["reason"] = rule; rejected.append(r)

bad_any = pd.concat([b for b in checks.values()], axis=1).any(axis=1)
good = df[~bad_any]
if rejected:
    pd.concat(rejected).to_csv(REPORTS / "rejected_rows.csv", index=False)
good.to_csv(DATA / "validated.csv", index=False)
print(f"\n{len(good):,} rows passed, {int(bad_any.sum())} rejected -> reports/rejected_rows.csv")

# Gate: if more than 5% of rows are bad, stop the pipeline (exit code 1), like a failing CI test.
if bad_any.mean() > 0.05:
    raise SystemExit("Too much bad data - pipeline stopped.")
