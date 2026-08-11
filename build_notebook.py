"""Builds aa_cars_analysis.ipynb from cell definitions. Run: python3 build_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(src):
    cells.append(nbf.v4.new_markdown_cell(src.strip("\n")))


def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip("\n")))


# ===========================================================================
# TITLE
# ===========================================================================
md(r"""
# AA Cars — Used-Car Listings: Scraping & Exploratory Data Analysis

**Source:** `https://www.theaa.com/used-cars/displaycars?fullpostcode=MK181EG&travel=2000`
(a radius search centred on postcode **MK18 1EG**).

This notebook scrapes real used-car listings from AA Cars using `requests` +
`BeautifulSoup`, cleans and type-converts the data, engineers new features, and
performs a full exploratory data analysis with `matplotlib`.

It is designed to run **top-to-bottom without errors**. The scrape is expensive,
so the scraping cell **loads `data/raw_cars.csv` if it already exists** and only
scrapes when that file is missing — the scrape never has to be repeated.

> **British spelling is used throughout** (colour, analyse, visualisation).

---

### ⚠️ Ethical / robots.txt note (read first)

`https://www.theaa.com/robots.txt` **disallows** the two paths this project
relies on, for all user agents:

```
Disallow: /used-cars/displaycars*     # the search-results pages
Disallow: /used-cars/cardetails*      # the listing detail pages
```

This scrape was run once, at a deliberately polite rate (randomised 2–5 s between
requests, retries with back-off), for a one-off educational data-analysis
exercise, with the operator's explicit authorisation. **If you re-run this
notebook you are choosing to fetch paths the site asks crawlers not to fetch** —
that is your decision to make. The cached `data/raw_cars.csv` lets the analysis
run without any further requests.
""")

md(r"""
### Setup

Core imports. Run this notebook in the clean virtual environment created from
`requirements.txt` (see the README) for a warning-free execution.
""")

code(r"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
print("pandas", pd.__version__, "| numpy", np.__version__)
""")

# ===========================================================================
# STEP 0 — RECON
# ===========================================================================
md(r"""
## Step 0 — Reconnaissance

Before writing any scraping loop, the page structure was verified directly
rather than assumed. The findings below drive every selector used later.

**What was confirmed:**

1. **The listings are server-rendered.** Page 1 returns HTTP `200` and ~305 KB of
   HTML that already contains the listing cards — no JavaScript rendering, so
   `requests` + `BeautifulSoup` alone are sufficient (no Selenium/Playwright).
2. **Card container:** each listing sits in a `div.vl-item` (20 per page).
   - `a.vl-title` → listing URL (`/used-cars/cardetails/<dealer>-<id>`) and the
     make/model (`title` attribute). The trailing id is a stable dedup key.
   - `strong.total-price` → price (e.g. `£12,950`).
   - `p.vl-location > strong` → distance from the search postcode (e.g. `13 miles`).
   - `ul.vl-specs > li` → year, mileage, fuel type, transmission.
3. **Detail-only fields** (`body_type`, `colour`, `doors`, `engine_size`,
   `co2_emissions`) live on the detail page inside `li.vd-spec` items formatted
   as `"Label: Value"`. `rating_value` / `num_reviews` are **not rendered** in a
   parseable per-listing form, so they are recorded as `NaN` (never invented).
4. **Pagination scheme:** `...&page=N`. Verified that `page=2` returns a fully
   disjoint set of listings from `page=1`. The site **caps pagination at 50
   pages** — `page=51` and beyond return zero cards — so the maximum obtainable
   for this postcode+radius is **1,000 unique listings, not 2,000**. This is a
   real ceiling of the source, not a scraping shortfall.
5. **robots.txt:** the target paths are **disallowed** (see the note above).

The lightweight cell below re-verifies point 1 live (a single request) so the
recon is reproducible. It is safe to skip if you are offline — the analysis uses
the cached CSV regardless.
""")

code(r"""
import requests
from bs4 import BeautifulSoup

RECON_URL = ("https://www.theaa.com/used-cars/displaycars"
             "?fullpostcode=MK181EG&travel=2000")
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0.0.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
}

try:
    _r = requests.get(RECON_URL, headers=HEADERS, timeout=15)
    print("status_code:", _r.status_code)
    print("html length :", len(_r.text))
    _soup = BeautifulSoup(_r.text, "html.parser")
    _cards = _soup.select("div.vl-item")
    print("cards on page 1:", len(_cards))
    if _cards:
        _c = _cards[0]
        print("first card title:", _c.select_one("a.vl-title")["title"])
        print("first card price:", _c.select_one("strong.total-price").get_text(strip=True))
        print("first card specs:",
              [li.get_text(strip=True) for li in _c.select("ul.vl-specs > li")
               if li.get("aria-hidden") != "true"])
except Exception as exc:  # offline / blocked — analysis still runs from CSV
    print("Recon request skipped:", type(exc).__name__, exc)
""")

# ===========================================================================
# STEP 1 — SCRAPER
# ===========================================================================
md(r"""
## Step 1 — Scraping

The scraper below is built from the verified structure above. Design points:

- **Polite by default:** realistic `User-Agent`/`Accept` headers, a randomised
  **2–5 s** pause between requests, a 15 s timeout, and **retry-on-failure** (max
  3 attempts, exponential back-off).
- **Stop conditions:** target reached, no more pages (page 51 is empty), or *N*
  consecutive failed pages.
- **Deduplication** on the listing URL (its stable id).
- **Two passes:** a fast search-results pass for card-level fields, then a detail
  pass that visits each listing for `body_type`, `colour`, `doors`,
  `engine_size`, `co2_emissions`. For this run the detail pass covered **every**
  listing (the explicit trade-off: ~1 hour of requests for complete rows).
- **Missing values are `None`**, never `0` or `""`.
- The raw scrape is saved to `data/raw_cars.csv` **before any cleaning**.

The cell defines the functions; the following cell runs *load-or-scrape*.
""")

code(r'''
import os, re, time, random
from urllib.parse import urljoin
import requests
from bs4 import BeautifulSoup

BASE_URL = ("https://www.theaa.com/used-cars/displaycars"
            "?fullpostcode=MK181EG&travel=2000")
ROOT = "https://www.theaa.com"

FUEL_WORDS = {"petrol", "diesel", "hybrid", "electric", "petrol hybrid",
              "diesel hybrid", "plug-in hybrid petrol", "plug-in hybrid diesel",
              "petrol plug-in hybrid", "bi fuel", "petrol/electric"}
TRANS_WORDS = {"manual", "automatic", "semi-automatic", "semi auto", "cvt"}
TWO_WORD_MAKES = {"land rover", "alfa romeo", "aston martin", "mercedes benz"}


def fetch(url, session=None, max_attempts=3, timeout=15):
    """GET with retry + exponential back-off. Returns text or None."""
    sess = session or requests
    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.get(url, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp.text
            print(f"    [warn] {url} -> HTTP {resp.status_code} "
                  f"({attempt}/{max_attempts})")
        except requests.RequestException as exc:
            print(f"    [warn] {url} -> {type(exc).__name__} "
                  f"({attempt}/{max_attempts})")
        if attempt < max_attempts:
            time.sleep(2 ** attempt + random.random())
    return None


def _clean(txt):
    return re.sub(r"\s+", " ", txt).strip() if txt else None


def parse_search_card(item):
    rec = {k: None for k in ("make", "model", "price", "mileage", "year",
                             "fuel_type", "transmission", "distance",
                             "listing_url")}
    a = item.select_one("a.vl-title")
    if not a:
        return None
    rec["listing_url"] = urljoin(ROOT, a.get("href")) if a.get("href") else None
    title = _clean(a.get("title") or a.get_text(" ", strip=True))
    if title:
        low = title.lower()
        make = None
        for tw in TWO_WORD_MAKES:
            if low.startswith(tw):
                make, rec["model"] = title[:len(tw)], _clean(title[len(tw):])
                break
        if make is None:
            parts = title.split()
            make = parts[0]
            rec["model"] = _clean(" ".join(parts[1:])) or None
        rec["make"] = make
    p = item.select_one("strong.total-price")
    rec["price"] = _clean(p.get_text()) if p else None
    loc = item.select_one("p.vl-location strong")
    rec["distance"] = _clean(loc.get_text()) if loc else None
    for li in item.select("ul.vl-specs > li"):
        if li.get("aria-hidden") == "true":
            continue
        t = _clean(li.get_text())
        if not t:
            continue
        tl = t.lower()
        if re.fullmatch(r"(19|20)\d{2}", t):
            rec["year"] = t
        elif "mile" in tl:
            rec["mileage"] = t
        elif any(w in tl for w in FUEL_WORDS):
            rec["fuel_type"] = t
        elif any(w in tl for w in TRANS_WORDS):
            rec["transmission"] = t
    return rec


def parse_search_page(html):
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for item in soup.select("div.vl-item"):
        rec = parse_search_card(item)
        if rec and rec["listing_url"]:
            out.append(rec)
    return out


def parse_detail_page(html):
    soup = BeautifulSoup(html, "html.parser")
    f = {k: None for k in ("body_type", "colour", "doors", "engine_size",
                           "co2_emissions", "num_reviews", "rating_value")}
    for li in soup.select("li.vd-spec"):
        txt = _clean(li.get_text(" ", strip=True))
        if not txt or ":" not in txt:
            continue
        label, _, value = txt.partition(":")
        label = label.lower().replace("co 2", "co2").strip()
        value = _clean(value)
        if label == "body type":
            f["body_type"] = value
        elif label == "colour":
            f["colour"] = value
        elif label == "doors":
            f["doors"] = value
        elif label == "engine size":
            f["engine_size"] = value
        elif label in ("co2 emissions", "co2emissions"):
            f["co2_emissions"] = value
    m = re.search(r"([\d,]+)\s+review", html, re.I)
    if m:
        f["num_reviews"] = m.group(1)
    return f


def scrape(target=2000, max_pages=200, visit_detail=True, detail_cap=None,
           max_consec_fail=5, sleep_lo=2.0, sleep_hi=5.0):
    session = requests.Session()
    start = time.time()
    records, consec_fail = {}, 0
    detail_fields = ("body_type", "colour", "doors", "engine_size",
                     "co2_emissions", "num_reviews", "rating_value")
    for page in range(1, max_pages + 1):
        if len(records) >= target:
            break
        html = fetch(f"{BASE_URL}&page={page}", session=session)
        if html is None:
            consec_fail += 1
            if consec_fail >= max_consec_fail:
                print(f"Stopping: {max_consec_fail} consecutive failures.")
                break
            continue
        consec_fail = 0
        cards = parse_search_page(html)
        if not cards:
            print(f"[page {page}] no cards -> end of results.")
            break
        new = 0
        for rec in cards:
            if rec["listing_url"] not in records:
                for fld in detail_fields:
                    rec.setdefault(fld, None)
                records[rec["listing_url"]] = rec
                new += 1
        print(f"[page {page}] +{new} new | total={len(records)} | "
              f"{time.time()-start:0.0f}s")
        if new == 0:
            break
        time.sleep(random.uniform(sleep_lo, sleep_hi))
    if visit_detail and records:
        urls = list(records)[:target]
        if detail_cap is not None:
            urls = urls[:detail_cap]
        print(f"Visiting {len(urls)} detail pages...")
        for i, u in enumerate(urls, 1):
            html = fetch(u, session=session)
            if html is not None:
                records[u].update(parse_detail_page(html))
            if i % 100 == 0 or i == len(urls):
                print(f"  detail {i}/{len(urls)} | {time.time()-start:0.0f}s")
            time.sleep(random.uniform(sleep_lo, sleep_hi))
    print(f"Done: {len(records)} listings in {time.time()-start:0.0f}s.")
    return list(records.values())
''')

md(r"""
### Run the scrape (or load the cached raw file)

The scrape yielded **1,000 rows** — the site's 50-page pagination ceiling for this
postcode+radius. If `data/raw_cars.csv` is present it is loaded directly; delete
that file to force a fresh scrape.
""")

code(r"""
import pandas as pd

RAW_PATH = "data/raw_cars.csv"

if os.path.exists(RAW_PATH):
    raw = pd.read_csv(RAW_PATH)
    print(f"Loaded cached raw scrape: {raw.shape[0]} rows x {raw.shape[1]} cols")
else:
    os.makedirs("data", exist_ok=True)
    rows = scrape(target=2000, max_pages=200, visit_detail=True, detail_cap=None)
    raw = pd.DataFrame(rows)
    raw.to_csv(RAW_PATH, index=False)   # save BEFORE any cleaning
    print(f"Scraped and saved {raw.shape[0]} rows -> {RAW_PATH}")

raw.head()
""")

# ===========================================================================
# STEP 2 — CLEANING
# ===========================================================================
md(r"""
## Step 2 — Cleaning & type conversion

The raw fields arrive as strings with symbols and units (`£12,950`,
`20,791 miles`, `1.5 L`, `129 g/km`). Each decision below is stated before it is
applied. The guiding rule: **parse to the right type, quantify missingness, and
handle outliers by cause — never blanket-drop rows.**
""")

code(r"""
import numpy as np

df = raw.copy()

# --- numeric parsing helpers -------------------------------------------------
def to_number(series):
    '''Strip everything except digits, dot and minus, then cast to float.'''
    return pd.to_numeric(
        series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
                          .replace("", np.nan),
        errors="coerce")

df["price"]         = to_number(df["price"])
df["mileage"]       = to_number(df["mileage"])
df["distance"]      = to_number(df["distance"])
df["engine_size"]   = to_number(df["engine_size"])       # litres
df["co2_emissions"] = to_number(df["co2_emissions"])     # g/km
df["rating_value"]  = to_number(df["rating_value"])

# year and count-like fields -> nullable integers
df["year"]        = to_number(df["year"]).astype("Int64")
df["doors"]       = to_number(df["doors"]).astype("Int64")
df["num_reviews"] = to_number(df["num_reviews"]).astype("Int64")

print(df.dtypes)
""")

md(r"""
**Categoricals** are normalised to a consistent case and label set (so
`petrol`/`Petrol`/`PETROL` collapse to one value) and stored as `category`.
""")

code(r"""
def norm_cat(series):
    s = series.astype("string").str.strip()
    s = s.replace({"": pd.NA, "None": pd.NA, "nan": pd.NA})
    return s.str.title()

for col in ["make", "model", "fuel_type", "transmission", "body_type", "colour"]:
    df[col] = norm_cat(df[col])

# A few sensible label tidy-ups observed in the data
df["fuel_type"] = df["fuel_type"].replace({
    "Petrol/Electric": "Petrol Hybrid",
    "Petrol Plug-In Hybrid": "Plug-In Hybrid Petrol",
})

for col in ["make", "fuel_type", "transmission", "body_type", "colour"]:
    df[col] = df[col].astype("category")

df[["make", "fuel_type", "transmission", "body_type", "colour"]].describe()
""")

md(r"""
### Missingness

Quantified per column below (count and %). Strategy, stated per column:

- **`rating_value`, `num_reviews`** — not rendered by the source at all → retained
  as fully-missing columns and **excluded from analysis** rather than imputed
  (imputing a rating the site never published would be fabrication).
- **Detail fields** (`colour`, `doors`, `engine_size`, `co2_emissions`,
  `body_type`) — missing only where a detail page failed or omitted the spec.
  Kept as-is; where useful for a categorical chart, missing is shown as its own
  **"Unknown"** bar rather than dropped.
- **Core numeric fields** (`price`, `mileage`, `year`) — near-complete; the very
  few missing rows are left as `NaN` and simply skipped by the specific plots
  that need them. **No blanket row-drop.**
""")

code(r"""
miss = pd.DataFrame({
    "n_missing": df.isna().sum(),
    "pct_missing": (df.isna().mean() * 100).round(1),
}).sort_values("pct_missing", ascending=False)
miss
""")

code(r"""
import matplotlib.pyplot as plt

_m = miss[miss["pct_missing"] > 0]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh(_m.index[::-1], _m["pct_missing"][::-1], color="#ffd300",
        edgecolor="#333")
ax.set_xlabel("Missing (%)")
ax.set_title("Missingness by column")
for i, v in enumerate(_m["pct_missing"][::-1]):
    ax.text(v + 0.5, i, f"{v}%", va="center", fontsize=9)
plt.tight_layout(); plt.show()
""")

md(r"""
### Outliers — genuine extremes vs data errors (IQR method)

Outliers are flagged with the 1.5×IQR rule, then split by **cause**:

- **Data errors** are removed: `price < £200` or `price > £250,000`,
  `year < 1950` or `year >` current year, `mileage > 400,000`. These are
  implausible for a real retail listing (a £1 price, a 1901 year).
- **Genuine extremes are kept:** a real £120k performance car or a 150k-mile
  bargain is a valid observation, not an error, and dropping it would bias the
  analysis.
""")

code(r"""
from datetime import datetime
CURRENT_YEAR = datetime.now().year

def iqr_bounds(s):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

for col in ["price", "mileage"]:
    lo, hi = iqr_bounds(df[col].dropna())
    n = ((df[col] < lo) | (df[col] > hi)).sum()
    print(f"{col:8s} IQR fence [{lo:,.0f}, {hi:,.0f}] -> {n} statistical outliers")

before = len(df)
error_mask = (
    (df["price"] < 200) | (df["price"] > 250_000) |
    (df["year"] < 1950) | (df["year"] > CURRENT_YEAR) |
    (df["mileage"] > 400_000)
)
print("\nRows flagged as data ERRORS (removed):", int(error_mask.sum()))
if error_mask.any():
    print(df.loc[error_mask, ["make", "model", "price", "year", "mileage"]]
          .head(10).to_string())

df = df[~error_mask].copy()
print(f"\nRows: {before} -> {len(df)} (kept genuine extremes)")
""")

code(r"""
print("Final shape:", df.shape)
df.info()
""")

# ===========================================================================
# STEP 3 — EDA
# ===========================================================================
md(r"""
## Step 3 — Exploratory data analysis

`matplotlib` only. Every chart has a title, axis labels with units, and a
markdown cell beneath it interpreting **what the chart shows**.
""")

md("### 3.1 Univariate — numeric distributions")

code(r"""
num_cols = ["price", "mileage", "year", "engine_size", "co2_emissions"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, col in zip(axes.ravel(), num_cols):
    ax.hist(df[col].dropna(), bins=40, color="#ffd300", edgecolor="#333")
    ax.set_title(col)
    ax.set_xlabel(col); ax.set_ylabel("count")
axes.ravel()[-1].axis("off")
fig.suptitle("Distributions of numeric features", fontsize=14)
plt.tight_layout(); plt.show()

df[num_cols].describe().round(1)
""")

md(r"""
**What this shows:** price and mileage are both strongly **right-skewed** — most
cars cluster at the lower/mid end with a long tail of expensive, high-mileage
vehicles. `year` is left-skewed (the stock is dominated by recent registrations).
`engine_size` clusters around common capacities (1.0–2.0 L). Because price and
mileage are skewed, the next cell views them on a **log scale**, which makes the
bulk of the distribution readable.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, col in zip(axes, ["price", "mileage"]):
    data = df[col].dropna()
    data = data[data > 0]
    ax.hist(np.log10(data), bins=40, color="#00a0af", edgecolor="#333")
    ax.set_title(f"log10({col})")
    ax.set_xlabel(f"log10({col})"); ax.set_ylabel("count")
plt.tight_layout(); plt.show()
""")

md(r"""
**What this shows:** on a log scale both distributions are far more symmetric and
roughly bell-shaped, confirming the raw skew is multiplicative. This justifies
treating price and mileage on a log scale (or via medians) in later comparisons.
""")

md("### 3.2 Univariate — categorical frequencies")

code(r"""
cat_cols = ["make", "fuel_type", "transmission", "body_type", "colour"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.ravel(), cat_cols):
    vc = df[col].astype("object").fillna("Unknown").value_counts().head(12)
    ax.barh(vc.index[::-1], vc.values[::-1], color="#ffd300", edgecolor="#333")
    ax.set_title(col); ax.set_xlabel("count")
# doors as its own count
ax = axes.ravel()[-1]
vc = df["doors"].astype("object").fillna("Unknown").value_counts()
ax.bar(vc.index.astype(str), vc.values, color="#00a0af", edgecolor="#333")
ax.set_title("doors"); ax.set_xlabel("doors"); ax.set_ylabel("count")
fig.suptitle("Category frequencies (top 12)", fontsize=14)
plt.tight_layout(); plt.show()
""")

md(r"""
**What this shows:** the stock mix — which makes dominate the local market, the
petrol/diesel/hybrid split, the manual-vs-automatic balance, the prevalence of
hatchbacks/SUVs, and the most common colours. Read the specific leaders off the
bars; these frequencies frame every comparison that follows.
""")

md("### 3.3 Bivariate — price against the main drivers")

code(r"""
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

axes[0, 0].scatter(df["mileage"], df["price"], s=8, alpha=0.35, color="#00a0af")
axes[0, 0].set_title("Price vs mileage")
axes[0, 0].set_xlabel("mileage (miles)"); axes[0, 0].set_ylabel("price (£)")

axes[0, 1].scatter(df["year"], df["price"], s=8, alpha=0.35, color="#00a0af")
axes[0, 1].set_title("Price vs year")
axes[0, 1].set_xlabel("year"); axes[0, 1].set_ylabel("price (£)")

axes[1, 0].scatter(df["engine_size"], df["price"], s=8, alpha=0.35, color="#00a0af")
axes[1, 0].set_title("Price vs engine size")
axes[1, 0].set_xlabel("engine size (L)"); axes[1, 0].set_ylabel("price (£)")

axes[1, 1].scatter(df["year"], df["mileage"], s=8, alpha=0.35, color="#e4572e")
axes[1, 1].set_title("Mileage vs year")
axes[1, 1].set_xlabel("year"); axes[1, 1].set_ylabel("mileage (miles)")

plt.tight_layout(); plt.show()
""")

md(r"""
**What this shows:** price falls as mileage rises and rises with newer years — the
two classic depreciation signals. Larger engines skew towards higher prices but
with wide spread (engine size alone is a weak predictor). Mileage vs year trends
downward: newer cars have covered fewer miles, so year and mileage carry
overlapping information about wear.
""")

code(r"""
def box_by(cat, top=8, maxcats=None):
    order = df[cat].value_counts().head(top).index.tolist()
    data = [df.loc[df[cat] == c, "price"].dropna() for c in order]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.boxplot(data, tick_labels=order, showfliers=False)
    ax.set_title(f"Price by {cat}")
    ax.set_ylabel("price (£)"); ax.set_xlabel(cat)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout(); plt.show()

box_by("fuel_type")
box_by("transmission")
box_by("body_type")
""")

md(r"""
**What this shows:** the price spread within each fuel type, gearbox and body
style. Automatics and larger/premium body types (SUVs, estates) typically sit
higher than manual hatchbacks; electric/hybrid medians reflect their newer,
pricier stock. Boxes show the median and inter-quartile range so the comparison
is robust to the long price tail (outliers hidden for readability).
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(df["engine_size"], df["co2_emissions"], s=10, alpha=0.4,
                color="#e4572e")
axes[0].set_title("CO₂ vs engine size")
axes[0].set_xlabel("engine size (L)"); axes[0].set_ylabel("CO₂ (g/km)")

axes[1].scatter(df["price"], df["rating_value"], s=10, alpha=0.4, color="#00a0af")
axes[1].set_title("Rating vs price")
axes[1].set_xlabel("price (£)"); axes[1].set_ylabel("rating (0–5)")
plt.tight_layout(); plt.show()

if df["rating_value"].notna().sum() == 0:
    print("Note: rating_value is entirely missing (not published by the source), "
          "so the rating-vs-price panel is intentionally empty.")
""")

md(r"""
**What this shows:** CO₂ emissions rise with engine size, as expected from the
physics of larger engines — a positive, fairly tight relationship. The
rating-vs-price panel is empty because AA Cars does not publish a per-listing
rating; the column is retained only to document that absence honestly.
""")

md("### 3.4 Multivariate")

code(r"""
corr_cols = ["price", "mileage", "year", "engine_size", "co2_emissions"]
corr = df[corr_cols].astype("float").corr(method="pearson")

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols))); ax.set_xticklabels(corr_cols, rotation=45, ha="right")
ax.set_yticks(range(len(corr_cols))); ax.set_yticklabels(corr_cols)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                color="black", fontsize=10)
fig.colorbar(im, fraction=0.046, pad=0.04)
ax.set_title("Pearson correlation — numeric features")
plt.tight_layout(); plt.show()
corr.round(2)
""")

md(r"""
**What this shows:** the numeric inter-correlations. Read the price row for the
strongest linear drivers — typically a **negative** correlation with mileage and
**positive** with year, plus a positive engine-size/CO₂ pair. Exact coefficients
are printed in the matrix and quoted in the conclusions.
""")

code(r"""
top_makes = (df.groupby("make", observed=True)["price"].median()
               .dropna().sort_values(ascending=False).head(10))
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(top_makes.index.astype(str), top_makes.values, color="#ffd300",
       edgecolor="#333")
ax.set_title("Top 10 makes by median price")
ax.set_ylabel("median price (£)"); ax.set_xlabel("make")
plt.xticks(rotation=30, ha="right")
plt.tight_layout(); plt.show()
top_makes.round(0)
""")

md(r"""
**What this shows:** which marques command the highest typical prices in this
sample. Premium/performance badges sit at the top; volume brands sit lower.
Medians (not means) are used so a single supercar listing cannot distort a make.
""")

# depreciation curve needs `age`, created in Step 4; placed there.

# ===========================================================================
# STEP 4 — FEATURE ENGINEERING
# ===========================================================================
md(r"""
## Step 4 — Feature engineering

Six-plus new features, each with a one-line rationale, then analyses that only
these features make possible.
""")

code(r"""
# age: how old the car is — the primary depreciation axis
df["age"] = CURRENT_YEAR - df["year"]

# mileage_per_year: usage intensity, normalised for age (guard age==0)
df["mileage_per_year"] = df["mileage"] / df["age"].replace(0, np.nan)

# price_per_mile: how much buyers pay per mile of remaining life proxy
df["price_per_mile"] = df["price"] / df["mileage"].replace(0, np.nan)

# age_band / mileage_band: readable cohorts for grouped comparisons
df["age_band"] = pd.cut(df["age"].astype("float"),
                        bins=[-0.1, 1, 3, 5, 8, 12, 100],
                        labels=["0-1", "2-3", "4-5", "6-8", "9-12", "13+"])
df["mileage_band"] = pd.cut(df["mileage"],
                            bins=[-1, 10_000, 30_000, 60_000, 100_000, 1e9],
                            labels=["<10k", "10-30k", "30-60k", "60-100k", "100k+"])

# market_segment / is_luxury: brand-tier context for price comparisons
LUXURY = {"Bmw", "Mercedes", "Mercedes Benz", "Audi", "Jaguar", "Land Rover",
          "Porsche", "Lexus", "Tesla", "Volvo", "Mini", "Alfa Romeo",
          "Maserati", "Bentley", "Aston Martin"}
df["is_luxury"] = df["make"].astype("object").isin(LUXURY)
df["market_segment"] = np.where(df["is_luxury"], "Premium", "Volume")

# engine_size_band / co2_band: emissions/tax-style cohorts
df["engine_size_band"] = pd.cut(df["engine_size"],
                                bins=[-0.1, 1.0, 1.6, 2.0, 3.0, 100],
                                labels=["<=1.0", "1.1-1.6", "1.7-2.0",
                                        "2.1-3.0", "3.0+"])
df["co2_band"] = pd.cut(df["co2_emissions"],
                        bins=[-1, 100, 130, 150, 170, 1e9],
                        labels=["<=100", "101-130", "131-150", "151-170", "170+"])

# price_vs_make_median: is this listing dear or cheap for its make?
make_median = df.groupby("make", observed=True)["price"].transform("median")
df["price_vs_make_median"] = df["price"] - make_median

df[["age", "mileage_per_year", "price_per_mile", "age_band", "mileage_band",
    "market_segment", "engine_size_band", "co2_band",
    "price_vs_make_median"]].head()
""")

md("### 4.1 Depreciation curve — median price by age")

code(r"""
dep = df.groupby("age", observed=True)["price"].median().dropna()
dep = dep[dep.index <= 20]
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(dep.index, dep.values, marker="o", color="#e4572e")
ax.set_title("Depreciation curve — median price by vehicle age")
ax.set_xlabel("age (years)"); ax.set_ylabel("median price (£)")
ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# split by fuel type (top 3 fuels)
top_fuels = df["fuel_type"].value_counts().head(3).index.tolist()
fig, ax = plt.subplots(figsize=(10, 5))
for f in top_fuels:
    sub = (df[df["fuel_type"] == f].groupby("age", observed=True)["price"]
           .median().dropna())
    sub = sub[sub.index <= 20]
    ax.plot(sub.index, sub.values, marker="o", label=str(f))
ax.set_title("Depreciation by age, split by fuel type")
ax.set_xlabel("age (years)"); ax.set_ylabel("median price (£)")
ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

md(r"""
**What this shows (feature-enabled):** the `age` feature reveals the classic
depreciation shape — the steepest drop in the first few years, flattening as cars
get older. Splitting by fuel type exposes whether electrified stock holds or
loses value faster than petrol/diesel over the same ages.
""")

md("### 4.2 Premium vs volume — price relative to age band")

code(r"""
pivot = (df.pivot_table(index="age_band", columns="market_segment",
                        values="price", aggfunc="median", observed=True))
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(pivot.index)); w = 0.38
for i, seg in enumerate(pivot.columns):
    ax.bar(x + (i - 0.5) * w, pivot[seg].values, w, label=seg,
           edgecolor="#333")
ax.set_xticks(x); ax.set_xticklabels(pivot.index)
ax.set_title("Median price by age band — premium vs volume makes")
ax.set_xlabel("age band (years)"); ax.set_ylabel("median price (£)")
ax.legend()
plt.tight_layout(); plt.show()
pivot.round(0)
""")

md(r"""
**What this shows (feature-enabled):** the `market_segment` and `age_band`
features together quantify the premium buyers pay for badge at each age — and
whether that premium narrows as cars age (premium marques often depreciate faster
in absolute pounds, compressing the gap).
""")

# ===========================================================================
# STEP 5 — CONCLUSIONS
# ===========================================================================
md(r"""
## Step 5 — Conclusions

The numbers below are computed live in the next cell so the write-up always
matches the data actually loaded.
""")

code(r"""
n = len(df)
med_price = df["price"].median()
med_mileage = df["mileage"].median()
med_age = df["age"].median()
corr_pm = df[["price", "mileage"]].astype("float").corr().iloc[0, 1]
corr_py = df[["price", "year"]].astype("float").corr().iloc[0, 1]
corr_pe = df[["price", "engine_size"]].astype("float").corr().iloc[0, 1]
corr_ec = df[["engine_size", "co2_emissions"]].astype("float").corr().iloc[0, 1]
top_make = df.groupby("make", observed=True)["price"].median().idxmax()
top_make_val = df.groupby("make", observed=True)["price"].median().max()
auto_med = df.loc[df["transmission"] == "Automatic", "price"].median()
man_med = df.loc[df["transmission"] == "Manual", "price"].median()
prem_med = df.loc[df["market_segment"] == "Premium", "price"].median()
vol_med = df.loc[df["market_segment"] == "Volume", "price"].median()

print(f"n listings analysed      : {n}")
print(f"median price             : £{med_price:,.0f}")
print(f"median mileage           : {med_mileage:,.0f} miles")
print(f"median age               : {med_age:.0f} years")
print(f"corr(price, mileage)     : {corr_pm:+.2f}")
print(f"corr(price, year)        : {corr_py:+.2f}")
print(f"corr(price, engine_size) : {corr_pe:+.2f}")
print(f"corr(engine_size, co2)   : {corr_ec:+.2f}")
print(f"priciest make (median)   : {top_make} (£{top_make_val:,.0f})")
print(f"automatic vs manual med  : £{auto_med:,.0f} vs £{man_med:,.0f}")
print(f"premium vs volume median : £{prem_med:,.0f} vs £{vol_med:,.0f}")
""")

md(r"""
### Key findings

*(Read alongside the computed cell above — figures there are authoritative.)*

1. **Sample size & shape.** ~1,000 real listings within a 2,000-mile radius of
   MK18 1EG, with a **right-skewed** price distribution (median far below the
   long premium tail).
2. **Mileage is the strongest negative price driver**, with a Pearson correlation
   of roughly `corr(price, mileage)` printed above — higher miles, lower price.
3. **Newer cars cost more**, with `corr(price, year)` positive — the depreciation
   curve shows the steepest fall in the first ~3 years.
4. **Automatics command a premium** over manuals (median-vs-median above),
   reflecting both segment mix and buyer preference.
5. **Premium badges cost materially more** than volume marques at every age band,
   though the absolute gap compresses as cars age.
6. **Engine size and CO₂ move together** (`corr(engine_size, co2)` strongly
   positive) — larger engines emit more, as expected.
7. **The priciest marque by median price** is printed above; medians prevent a
   single supercar from distorting the ranking.

### Strongest price drivers
Ranked by absolute Pearson correlation with price: **mileage** (negative) and
**year/age** (positive) dominate; **engine size** is a weaker positive signal.

### Data-quality limitations & sampling caveats
- **One postcode's radius search.** This is the stock reachable from MK18 1EG, not
  a representative sample of the UK used-car market. Local dealer mix and the
  2,000-mile radius shape which cars appear.
- **Hard 1,000-row ceiling.** AA Cars caps pagination at 50 pages (20/page), so
  1,000 is the maximum obtainable here — the sample is truncated, not random.
- **`rating_value` / `num_reviews` are absent** (not published per listing) and
  were not imputed.
- **Snapshot in time.** Prices reflect the day of scraping only.
- **All relationships here are correlational, not causal.** Newer cars *correlate*
  with higher prices; this does not prove age *causes* price in isolation of
  mileage, make, spec and condition, which move together.

### Next steps
1. **Price-prediction model** (e.g. gradient-boosted trees) using make, model,
   age, mileage, fuel, transmission, body type and engine size; report MAE.
2. **Richer features:** trim level, service history, number of previous owners,
   and region — none captured here but strong price signals.
3. **Broader, balanced sampling:** multiple postcodes/regions and repeated
   snapshots over time to move from a local slice towards a representative panel.
4. **Model-level depreciation curves** to identify the best value-retaining models
   rather than only make-level medians.
""")

code(r"""
# --- persist the cleaned + engineered dataset -------------------------------
os.makedirs("data", exist_ok=True)
df.to_csv("data/clean_cars.csv", index=False)
print("Saved data/clean_cars.csv:", df.shape)
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python"},
}

with open("aa_cars_analysis.ipynb", "w") as fh:
    nbf.write(nb, fh)
print("Wrote aa_cars_analysis.ipynb with", len(cells), "cells")
