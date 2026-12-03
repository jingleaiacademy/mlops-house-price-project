"""Phase 5 - Feature Engineering: turn raw columns into numbers a model can use."""
import pandas as pd
from common import DATA, CURRENT_YEAR, FEATURES, TARGET, banner

banner(5, "Feature Engineering")
df = pd.read_csv(DATA / "clean.csv")
print("before:", df[["size_sqft", "year_built", "location"]].iloc[0].to_dict())

df["size_sqft"] = df["size_sqft"].str.replace(r"[^0-9]", "", regex=True).astype(int)   # "1,800 sq ft" -> 1800
df["age_years"] = CURRENT_YEAR - df["year_built"]                                       # 2016 -> 10
df["location_code"] = df["location"].map({"Outskirts": 0, "Suburb": 1, "Downtown": 2}) # text -> number
df["has_garage"] = (df["garage"] == "Yes").astype(int)

print("after: ", df[["size_sqft", "age_years", "location_code"]].iloc[0].to_dict())
df.to_csv(DATA / "features.csv", index=False)
print(f"\nfeatures our simple model uses: {FEATURES}   target: {TARGET}")
print(f"{len(df):,} rows -> data/features.csv")
