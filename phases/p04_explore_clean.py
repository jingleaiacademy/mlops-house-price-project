"""Phase 4 - Explore & Clean: look at the data, then fix what you find."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import DATA, REPORTS, banner

banner(4, "Explore & Clean")
df = pd.read_csv(DATA / "validated.csv")
df["size_num"] = pd.to_numeric(df["size_sqft"].str.replace(r"[^0-9]", "", regex=True))
print(df[["size_num", "bedrooms", "year_built", "sold_price"]].describe().round(0).to_string())

# Explore: does size really move price?
corr = df["size_num"].corr(df["sold_price"])
print(f"\nsize vs price correlation: {corr:.2f}  (close to 1 = strong)")
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.scatter(df["size_num"], df["sold_price"] / 1000, s=3, alpha=0.3, color="#1DB954")
ax.set_xlabel("Size (sq ft)"); ax.set_ylabel("Sold price ($ thousands)"); ax.set_title("Bigger house, higher price")
fig.tight_layout(); fig.savefig(REPORTS / "size_vs_price.png", dpi=150)

# Clean: a $5 house is a typo, not a bargain. Remove prices far outside the normal range.
low = df["sold_price"] < 50_000
print(f"typo prices removed (< $50,000): {int(low.sum())} -> {df.loc[low, 'sold_price'].tolist()}")
df = df[~low].drop(columns="size_num")
df.to_csv(DATA / "clean.csv", index=False)
print(f"clean rows: {len(df):,} -> data/clean.csv   chart -> reports/size_vs_price.png")
