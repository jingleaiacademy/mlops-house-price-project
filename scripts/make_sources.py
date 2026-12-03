"""Creates the raw source files used in the workshop (run once by the author).

The data is synthetic but realistic: price ~= $200 x size + $15k x beds - $1k x age + $50k, plus noise.
A few broken rows are added on purpose so Phase 3 and Phase 4 have something to catch.
"""
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
OUT = Path(__file__).resolve().parents[1] / "data"

def make_sales(n, price_per_sqft, start_id, start_date, months, size_mean=1900):
    ids = np.arange(start_id, start_id + n)
    size = np.clip(rng.normal(size_mean, 450, n), 600, 4200).round(-1).astype(int)
    beds = np.clip(np.round(size / 650 + rng.normal(0, 0.6, n)), 1, 6).astype(int)
    year_built = rng.integers(1976, 2026, n)
    age = 2026 - year_built
    location = rng.choice(["Downtown", "Suburb", "Outskirts"], n, p=[0.3, 0.5, 0.2])
    garage = rng.choice(["Yes", "No"], n, p=[0.6, 0.4])
    base = price_per_sqft * size + 15000 * beds - 1000 * age + 50000
    price = (base * rng.normal(1.0, 0.04, n)).round(-3).astype(int)
    dates = pd.to_datetime(start_date) + pd.to_timedelta(rng.integers(0, months * 30, n), unit="D")
    return pd.DataFrame(dict(house_id=ids, size_sqft=size, bedrooms=beds, year_built=year_built,
                             location=location, garage=garage, sold_price=price, sold_date=dates.date))

def split_sources(df, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rec = df[["house_id", "size_sqft", "year_built", "location"]].copy()
    rec["size_sqft"] = rec["size_sqft"].map(lambda s: f"{s:,} sq ft")          # raw text, fixed in Phase 5
    rec.to_csv(folder / "property_records.csv", index=False)
    df[["house_id", "bedrooms", "garage"]].to_csv(folder / "listings.csv", index=False)
    df[["house_id", "sold_price", "sold_date"]].to_csv(folder / "past_sales.csv", index=False)

# Training history: 10,000 sales in 2025-26 at about $200 per sq ft
hist = make_sales(10_000, 200, 1, "2025-04-01", 12)
# Plant a few broken rows on purpose
hist.loc[5, "size_sqft"] = -200                    # impossible size      -> Phase 3 rejects
hist.loc[17, "sold_price"] = np.nan                # missing answer        -> Phase 3 rejects
hist.loc[29, "sold_price"] = 5                     # typo price ($5)       -> Phase 4 removes
hist.loc[41, "bedrooms"] = 0                       # impossible bedrooms   -> Phase 3 rejects
hist = pd.concat([hist, hist.iloc[[60, 61]]])      # duplicate sales       -> Phase 3 rejects
split_sources(hist, OUT / "sources")

# "3 months later": rates dropped, prices jumped to about $225 per sq ft, bigger homes selling
later = make_sales(3_000, 225, 20_001, "2026-07-01", 3, size_mean=2150)
later.to_csv(OUT / "new" / "sales_3_months_later.csv", index=False)
print("sources written:", len(hist), "historical rows,", len(later), "new rows")
