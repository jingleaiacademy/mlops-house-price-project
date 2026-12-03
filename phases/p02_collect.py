"""Phase 2 - Data Collection: pull 3 sources and join them into one table."""
import pandas as pd
from common import DATA, banner

banner(2, "Data Collection")
src = DATA / "sources"
records = pd.read_csv(src / "property_records.csv")   # size, year built, location
listings = pd.read_csv(src / "listings.csv")          # bedrooms, garage
sales = pd.read_csv(src / "past_sales.csv")           # the answer: sold price
print(f"property_records : {len(records):>6,} rows")
print(f"listings         : {len(listings):>6,} rows")
print(f"past_sales       : {len(sales):>6,} rows")

# Join on house_id. Problems are NOT fixed here: collection only gathers; Phase 3 judges.
df = records.merge(listings.drop_duplicates(), on="house_id").merge(sales.drop_duplicates(), on="house_id")
(DATA / "raw").mkdir(exist_ok=True)
out = DATA / "raw" / "house_sales.csv"
df.to_csv(out, index=False)
print(f"\njoined table     : {len(df):>6,} rows -> {out.relative_to(DATA.parent)}")
print(df.head(3).to_string(index=False))
import hashlib
sha = hashlib.sha256(out.read_bytes()).hexdigest()[:12]
print(f"data version (fingerprint): {sha}  <- every model will record which data it learned from")
print("in real teams: Airflow runs this daily, data lands in S3, DVC versions it")
