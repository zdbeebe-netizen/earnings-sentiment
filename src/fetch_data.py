"""Step 1: download earnings press releases from SEC EDGAR and daily prices.

Output: data/events.parquet with one row per earnings release:
  ticker, accepted_et, t0 (first trading session that can react),
  text, and raw/abnormal returns over each horizon.
"""
import re
import time
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from tqdm import tqdm

from config import (BENCHMARK, DATA, END_DATE, HORIZONS, PRIOR_CIKS, RAW,
                    SEC_USER_AGENT, START_DATE, TICKERS)

warnings.filterwarnings("ignore")
HEADERS = {"User-Agent": SEC_USER_AGENT}
_last = [0.0]


def sec_get(url):
    """GET with SEC's 10 requests/second limit respected."""
    wait = 0.12 - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    _last[0] = time.time()
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r


def ticker_to_cik():
    data = sec_get("https://www.sec.gov/files/company_tickers.json").json()
    return {v["ticker"]: int(v["cik_str"]) for v in data.values()}


def earnings_filings(cik):
    """All 8-K filings with Item 2.02 (Results of Operations) in the window."""
    d = sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    frames = [pd.DataFrame(d["filings"]["recent"])]
    for f in d["filings"].get("files", []):  # older filings live in extra pages
        frames.append(pd.DataFrame(sec_get(f"https://data.sec.gov/submissions/{f['name']}").json()))
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["form"] == "8-K") & df["items"].str.contains("2.02", regex=False)]
    df = df[(df["filingDate"] >= START_DATE) & (df["filingDate"] <= END_DATE)]
    return df[["accessionNumber", "acceptanceDateTime", "primaryDocument"]]


def pick_exhibit(names, primary):
    """Find the press-release exhibit (usually EX-99.1) in a filing's files."""
    htm = [n for n in names if n.lower().endswith((".htm", ".html"))
           and n != primary and "index" not in n.lower() and not re.match(r"R\d+\.htm", n)]
    ex99 = [n for n in htm if re.search(r"99", n)]
    if ex99:
        # Prefer 99.1 over 99.2 etc.
        ex99.sort(key=lambda n: (not re.search(r"99[-_.]?0?1(?!\d)", n), len(n)))
        return ex99[0]
    return htm[0] if htm else primary


def html_to_text(html):
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.decompose()
    text = soup.get_text(" ")
    return re.sub(r"\s+", " ", text).strip()


def fetch_release(cik, acc, primary):
    cache = RAW / f"{acc}.txt"
    if cache.exists():
        return cache.read_text()
    folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
    names = [i["name"] for i in sec_get(f"{folder}/index.json").json()["directory"]["item"]]
    doc = pick_exhibit(names, primary)
    text = html_to_text(sec_get(f"{folder}/{doc}").content)
    cache.write_text(text)
    return text


def first_reaction_session(accepted_et, sessions):
    """First trading session whose close can reflect the news.

    Released before 4pm ET on a trading day -> that day; otherwise the next one.
    """
    day = accepted_et.normalize().tz_localize(None)
    if accepted_et.hour < 16 and day in sessions:
        return day
    later = sessions[sessions > day]
    return later[0] if len(later) else pd.NaT


def add_returns(events, prices):
    """Returns from the close before t0 to the close h sessions later.

    Abnormal return = stock return minus SPY return over the same window.
    """
    sessions = prices.index
    rows = []
    for _, e in events.iterrows():
        t0 = first_reaction_session(e["accepted_et"], sessions)
        if pd.isna(t0) or e["ticker"] not in prices:
            continue
        i0 = sessions.get_loc(t0)
        if i0 == 0:
            continue
        row = dict(e, t0=t0)
        px, bm = prices[e["ticker"]], prices[BENCHMARK]
        for h in HORIZONS:
            j = i0 + h - 1
            if j >= len(sessions) or np.isnan(px.iloc[j]) or np.isnan(px.iloc[i0 - 1]):
                row[f"ret_{h}d"] = row[f"abret_{h}d"] = np.nan
                continue
            r = px.iloc[j] / px.iloc[i0 - 1] - 1
            b = bm.iloc[j] / bm.iloc[i0 - 1] - 1
            row[f"ret_{h}d"], row[f"abret_{h}d"] = r, r - b
        # Pre-release momentum (20 sessions before), useful as a control.
        if i0 >= 21:
            row["pre_ret_20d"] = px.iloc[i0 - 1] / px.iloc[i0 - 21] - 1
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ciks = ticker_to_cik()
    records = []
    for tk in tqdm(TICKERS, desc="EDGAR"):
        if tk not in ciks:
            print(f"  no CIK for {tk}")
            continue
        # A company can change SEC registrant (e.g., a new holding company), so pull every CIK it has used.
        for cik in [ciks[tk]] + PRIOR_CIKS.get(tk, []):
            try:
                filings = earnings_filings(cik)
            except Exception as ex:
                print(f"  {tk}: {ex}")
                continue
            records += releases_for(tk, cik, filings)
    events = pd.DataFrame(records)
    _finish(events)


def releases_for(tk, cik, filings):
    records = []
    for _, f in filings.iterrows():
        try:
            text = fetch_release(cik, f["accessionNumber"], f["primaryDocument"])
        except Exception as ex:
            print(f"  {tk} {f['accessionNumber']}: {ex}")
            continue
        # Keep real earnings releases only. Item 2.02 is also used for things like
        # Tesla's delivery reports and director announcements, which never report per-share results.
        if len(text) < 1500 or not re.search(r"per share|\bEPS\b|per diluted", text, re.I):
            continue
        records.append({
            "ticker": tk,
            "accession": f["accessionNumber"],
            "accepted_et": pd.Timestamp(f["acceptanceDateTime"]).tz_convert("America/New_York"),
            "text": text,
        })
    return records


def _finish(events):
    # Some firms file more than one 2.02 8-K a quarter (e.g., amendments). Keep the first per ~2 weeks.
    events = events.drop_duplicates("accession").sort_values(["ticker", "accepted_et"])
    gap = events.groupby("ticker")["accepted_et"].diff().dt.days
    events = events[gap.isna() | (gap > 14)].reset_index(drop=True)
    print(f"{len(events)} earnings releases")

    prices = yf.download(TICKERS + [BENCHMARK], start="2022-11-01", end=END_DATE,
                         auto_adjust=True, progress=False, threads=False)["Close"]
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    missing = [t for t in TICKERS + [BENCHMARK] if t not in prices or prices[t].isna().all()]
    if missing:
        raise SystemExit(f"Price download failed for {missing}; re-run.")
    prices.to_parquet(DATA / "prices.parquet")

    events = add_returns(events, prices)
    events.to_parquet(DATA / "events.parquet")
    print(f"Saved {len(events)} events with returns -> data/events.parquet")


if __name__ == "__main__":
    main()
