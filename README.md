# AA Cars — Used-Car Scraping & Exploratory Data Analysis

An end-to-end project that scrapes real used-car listings from **AA Cars**
(`theaa.com/used-cars`) and performs a full exploratory data analysis. The single
headline deliverable is a Jupyter notebook that runs top-to-bottom without errors.

**Search used:** radius search centred on postcode **MK18 1EG**, 2,000-mile travel:
`https://www.theaa.com/used-cars/displaycars?fullpostcode=MK181EG&travel=2000`

---

## ⚠️ robots.txt / ethics note

`https://www.theaa.com/robots.txt` **disallows** both paths this project uses, for
all user agents:

```
Disallow: /used-cars/displaycars*     # search-results pages
Disallow: /used-cars/cardetails*      # listing detail pages
```

The scrape was run **once**, at a deliberately polite rate (randomised 2–5 s between
requests, retries with exponential back-off, realistic headers), for a one-off
educational analysis, with the operator's explicit authorisation. The cached
`data/raw_cars.csv` means the analysis re-runs with **no further requests**. If you
re-run the scraper you are choosing to fetch paths the site asks crawlers not to
fetch — that is your decision.

---

## What it does

1. **Recon** — verifies the page is server-rendered and maps the exact selectors
   before writing any scraping loop (no guessing).
2. **Scrape** — `requests` + `BeautifulSoup` only. A fast search-results pass for
   card-level fields, then a detail-page pass for the rest. Retries, back-off,
   randomised delays, dedup on listing id, missing → `NaN` (never faked).
3. **Clean** — strips symbols/units, casts types (nullable `Int64` where
   appropriate), normalises categoricals, quantifies missingness, and separates
   genuine outliers from data errors via the IQR method.
4. **EDA** — univariate, bivariate and multivariate analysis with `matplotlib`;
   every chart is interpreted in a markdown cell beneath it.
5. **Feature engineering** — 9 new features (age, mileage/year, price/mile, bands,
   market segment, price-vs-make-median) plus analyses they enable.
6. **Conclusions** — quantified findings, price drivers, limitations, next steps.

## How to run

```bash
# 1. Create a clean environment (recommended — avoids a broken system numpy)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2a. Just reproduce the analysis (uses the cached data/raw_cars.csv — no scraping)
jupyter nbconvert --to notebook --execute --inplace aa_cars_analysis.ipynb
#    ...or open it interactively:
jupyter notebook aa_cars_analysis.ipynb

# 2b. (Optional) re-run the real scrape from scratch (~1 hour, hits the site)
rm data/raw_cars.csv        # the notebook scrapes only if this file is absent
#    or run the standalone scraper:
python run_scrape.py
```

The notebook **loads `data/raw_cars.csv` if it exists** and only scrapes when it is
missing, so it always runs top-to-bottom quickly and the scrape is never repeated.

## Files

```
aa_cars_analysis.ipynb   # main notebook — runs top-to-bottom, outputs saved
data/raw_cars.csv        # raw scrape (1,000 listings, pre-cleaning)
data/clean_cars.csv      # cleaned + feature-engineered dataset
scraper.py               # reusable scraper (fetch/parse/scrape functions)
run_scrape.py            # standalone runner -> data/raw_cars.csv
build_notebook.py        # regenerates the notebook from source
requirements.txt
README.md
```

## Dataset at a glance

- **1,000 unique listings.** This is the **hard ceiling** for this search: AA Cars
  caps pagination at **50 pages × 20 cards**, so `page=51` onward returns nothing.
  The target of ~2,000 is not reachable for a single postcode+radius. A smaller
  *real* dataset was collected — **no data was fabricated to reach 2,000.**
- Card-level fields (make, model, price, mileage, year, fuel, distance) are ~100%
  populated. `transmission` ~71%. Detail fields (body type, colour, doors, engine
  size, CO₂) ~93–97% (a handful of detail pages failed and are `NaN`).
- `rating_value` and `num_reviews` are **not published per listing** by AA Cars, so
  they are retained as empty columns — **not imputed**.

## Headline findings (from this sample)

*(All figures are computed live in the notebook; relationships are **correlational,
not causal**.)*

- **The sample is not representative of the UK market.** It is dominated by the
  VW Group and premium marques — **Audi (293), Volkswagen (205), Škoda (155),
  Land Rover (145), BMW (106)** — and skews **nearly new** (median registration
  **2025**, median age **1 year**, median mileage **~10,800 miles**). This reflects
  the specific dealer stock reachable from MK18 1EG, not the national used market.
- **Median price ≈ £28,999** (mean £33,157; range £6,600–£132,999). No rows were
  removed as data errors — every extreme was a plausible real listing.
- **Engine size is the strongest linear price driver here: Pearson r ≈ +0.74.**
- **Price rises with registration year (r ≈ +0.30)** and **falls with mileage
  (r ≈ −0.21).** The weaker-than-expected mileage signal is a consequence of the
  near-new, low-mileage skew (little mileage spread to price against).
- **Automatics command a large premium: median £36,800 vs £17,200 for manuals** —
  largely a segment-mix effect (premium/SUV stock is mostly automatic).
- **Premium marques cost more at every age: median £36,221 vs £22,356** for volume
  makes.
- **Land Rover is the priciest make by median (£46,980).**
- **Engine size and CO₂ move together (r ≈ +0.54)** — larger engines emit more.

## Limitations & next steps

- One postcode's radius search, one point in time, capped at 1,000 rows — treat as
  a **local dealer-stock slice**, not a UK sample.
- No trim, service history, previous owners, or condition — all strong price
  signals absent here.
- Natural next step: a **price-prediction model** (gradient-boosted trees) on
  make/model/age/mileage/fuel/transmission/body/engine, plus broader multi-postcode
  and multi-date sampling to move towards representativeness.
```
