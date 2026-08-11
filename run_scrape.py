"""Full production scrape: 2,000 listings, detail pages for ALL of them.
Saves raw output to data/raw_cars.csv (with periodic checkpoints)."""
import os
import pandas as pd
import scraper

OUT = os.path.join(os.path.dirname(__file__), "data", "raw_cars.csv")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

rows = scraper.scrape(
    target=2000,
    max_pages=200,
    visit_detail=True,
    detail_cap=None,        # detail page for every listing
    max_consec_fail=5,
    sleep_lo=2.0,
    sleep_hi=5.0,
    verbose=True,
    checkpoint_path=OUT,    # periodic + final save
)

df = pd.DataFrame(rows)
df.to_csv(OUT, index=False)
print(f"\nSaved {len(df)} rows x {df.shape[1]} cols -> {OUT}")
print("Null counts:\n", df.isna().sum())
