"""
AA Cars scraper — requests + BeautifulSoup only.

Scheme verified during reconnaissance (see README / notebook Step 0):
  * Search results: <BASE>&page=N   (20 cards per page, param is &page=)
  * Card container:  div.vl-item
      - a.vl-title        -> listing_url (href) + make/model (title attr)
      - strong.total-price-> price
      - p.vl-location > strong -> distance ("13 miles")
      - ul.vl-specs > li  -> year / mileage / fuel / transmission
  * Detail page: /used-cars/cardetails/<id>
      - li.vd-spec "Label: Value" -> body_type, colour, doors,
        engine_size, co2_emissions (also confirms mileage/year/fuel/trans)
      - rating_value / num_reviews attempted, else None

NOTE: theaa.com/robots.txt disallows /used-cars/displaycars* and
/used-cars/cardetails*. The user explicitly authorised this scrape.
"""
import time
import random
import re
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = ("https://www.theaa.com/used-cars/displaycars"
            "?fullpostcode=MK181EG&travel=2000")
ROOT = "https://www.theaa.com"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/124.0.0.0 Safari/537.36"),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-GB,en;q=0.9",
}

FUEL_WORDS = {"petrol", "diesel", "hybrid", "electric", "petrol hybrid",
              "diesel hybrid", "plug-in hybrid petrol", "plug-in hybrid diesel",
              "petrol plug-in hybrid", "bi fuel", "petrol/electric"}
TRANS_WORDS = {"manual", "automatic", "semi-automatic", "semi auto", "cvt"}


# ---------------------------------------------------------------------------
# Networking
# ---------------------------------------------------------------------------
def fetch(url, session=None, max_attempts=3, timeout=15):
    """GET a URL with retry + exponential backoff. Returns text or None."""
    sess = session or requests
    for attempt in range(1, max_attempts + 1):
        try:
            resp = sess.get(url, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                return resp.text
            # 4xx other than 429 is unlikely to recover; still retry a bit
            print(f"    [warn] {url} -> HTTP {resp.status_code} "
                  f"(attempt {attempt}/{max_attempts})")
        except requests.RequestException as exc:
            print(f"    [warn] {url} -> {exc.__class__.__name__} "
                  f"(attempt {attempt}/{max_attempts})")
        if attempt < max_attempts:
            time.sleep(2 ** attempt + random.random())  # 2s,4s + jitter
    return None


def polite_sleep(lo=2.0, hi=5.0):
    time.sleep(random.uniform(lo, hi))


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------
def _clean(txt):
    return re.sub(r"\s+", " ", txt).strip() if txt else None


def parse_search_card(item):
    """Parse one div.vl-item search-result card into a dict (card-level fields)."""
    rec = {k: None for k in (
        "make", "model", "price", "mileage", "year", "fuel_type",
        "transmission", "distance", "listing_url")}

    title_a = item.select_one("a.vl-title")
    if not title_a:
        return None
    href = title_a.get("href")
    rec["listing_url"] = urljoin(ROOT, href) if href else None

    full_title = _clean(title_a.get("title") or title_a.get_text(" ", strip=True))
    if full_title:
        parts = full_title.split()
        # Two-word makes handled explicitly; otherwise first token is the make.
        two_word = {"land rover", "alfa romeo", "aston martin", "mercedes benz"}
        lowered = full_title.lower()
        make = None
        for tw in two_word:
            if lowered.startswith(tw):
                make = full_title[:len(tw)]
                rec["model"] = _clean(full_title[len(tw):])
                break
        if make is None:
            make = parts[0]
            rec["model"] = _clean(" ".join(parts[1:])) or None
        rec["make"] = make

    price_el = item.select_one("strong.total-price")
    rec["price"] = _clean(price_el.get_text()) if price_el else None

    loc_el = item.select_one("p.vl-location strong")
    rec["distance"] = _clean(loc_el.get_text()) if loc_el else None

    # specs: year / mileage / fuel / transmission (skip aria-hidden bullets)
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
    """Return a list of card-level dicts from a search-results page."""
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for item in soup.select("div.vl-item"):
        rec = parse_search_card(item)
        if rec and rec["listing_url"]:
            out.append(rec)
    return out


def parse_detail_page(html):
    """Return detail-only fields from a listing detail page."""
    soup = BeautifulSoup(html, "html.parser")
    fields = {k: None for k in (
        "body_type", "colour", "doors", "engine_size", "co2_emissions",
        "num_reviews", "rating_value")}

    for li in soup.select("li.vd-spec"):
        txt = _clean(li.get_text(" ", strip=True))
        if not txt or ":" not in txt:
            continue
        label, _, value = txt.partition(":")
        label = label.lower().replace("co 2", "co2").strip()
        value = _clean(value)
        if label == "body type":
            fields["body_type"] = value
        elif label == "colour":
            fields["colour"] = value
        elif label == "doors":
            fields["doors"] = value
        elif label == "engine size":
            fields["engine_size"] = value
        elif label in ("co2 emissions", "co2emissions"):
            fields["co2_emissions"] = value

    # Rating / reviews are only present on some listings (dealer/model review).
    for el in soup.find_all(True):
        cl = " ".join(el.get("class") or []).lower()
        if "rating" in cl or "star" in cl:
            m = re.search(r"([0-5](?:\.\d)?)\s*(?:out of\s*5|/\s*5)?",
                          el.get_text(" ", strip=True))
            if m and fields["rating_value"] is None:
                val = float(m.group(1))
                if 0 <= val <= 5:
                    fields["rating_value"] = val
    m = re.search(r"([\d,]+)\s+review", html, re.I)
    if m:
        fields["num_reviews"] = m.group(1)
    return fields


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _checkpoint(records, path):
    if not path:
        return
    import pandas as pd
    pd.DataFrame(list(records.values())).to_csv(path, index=False)


def scrape(target=2000, max_pages=200, visit_detail=True, detail_cap=None,
           max_consec_fail=5, sleep_lo=2.0, sleep_hi=5.0, verbose=True,
           checkpoint_path=None):
    """
    Scrape up to `target` unique listings.

    visit_detail : if True, visit each listing's detail page for the extra
                   fields (body_type, colour, doors, engine_size, co2, rating).
    detail_cap   : max number of detail pages to visit (None = all collected).
                   Rows beyond the cap keep card-level fields; detail fields = None.
    """
    session = requests.Session()
    start = time.time()
    records = {}          # listing_url -> record dict
    consec_fail = 0
    detail_fields = ("body_type", "colour", "doors", "engine_size",
                     "co2_emissions", "num_reviews", "rating_value")

    for page in range(1, max_pages + 1):
        if len(records) >= target:
            break
        url = f"{BASE_URL}&page={page}"
        html = fetch(url, session=session)
        if html is None:
            consec_fail += 1
            if verbose:
                print(f"[page {page}] FAILED ({consec_fail}/{max_consec_fail})")
            if consec_fail >= max_consec_fail:
                print(f"Stopping: {max_consec_fail} consecutive page failures.")
                break
            continue
        consec_fail = 0
        cards = parse_search_page(html)
        if not cards:
            print(f"[page {page}] no cards found -> assuming end of results.")
            break
        new = 0
        for rec in cards:
            if rec["listing_url"] not in records:
                for f in detail_fields:
                    rec.setdefault(f, None)
                records[rec["listing_url"]] = rec
                new += 1
        if verbose:
            print(f"[page {page}] +{new} new | total={len(records)} | "
                  f"elapsed={time.time()-start:0.0f}s")
        if new == 0:
            print(f"[page {page}] no new listings -> stopping.")
            break
        _checkpoint(records, checkpoint_path)
        polite_sleep(sleep_lo, sleep_hi)

    # --- detail pass ---
    if visit_detail and records:
        urls = list(records.keys())[:target]
        if detail_cap is not None:
            urls = urls[:detail_cap]
        if verbose:
            print(f"\nVisiting {len(urls)} detail pages "
                  f"(cap={detail_cap})...")
        for i, u in enumerate(urls, 1):
            html = fetch(u, session=session)
            if html is not None:
                records[u].update(parse_detail_page(html))
            if i % 50 == 0:
                _checkpoint(records, checkpoint_path)
            if verbose and (i % 25 == 0 or i == len(urls)):
                print(f"  detail {i}/{len(urls)} | "
                      f"elapsed={time.time()-start:0.0f}s")
            polite_sleep(sleep_lo, sleep_hi)

    elapsed = time.time() - start
    print(f"\nDone. {len(records)} unique listings in {elapsed:0.0f}s.")
    return list(records.values())


if __name__ == "__main__":
    import pandas as pd
    rows = scrape(target=40, max_pages=2, visit_detail=True, detail_cap=6)
    df = pd.DataFrame(rows)
    print(df.shape)
    print(df.head())
