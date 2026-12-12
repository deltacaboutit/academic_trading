"""Daily option-chain collector: downloads every stock's chain from Yahoo Finance
after the close and adds it to this repo's options store. Replaces the copy from
Watchtower; it collects the same contracts, the same way.

    python -m atrade.collect_chains                 # today's session (or the last one, before 4:15 pm)
    python -m atrade.collect_chains --check         # only print how many stocks still need the session
    python -m atrade.collect_chains --tickers AAPL SPY --force

What is collected for each stock (as Watchtower did):
  - every expiry from the session day up to 90 calendar days out,
  - every call and put with open interest >= 5 and a reported implied volatility,
  - strike, IV, open interest, volume, bid, ask, last price, and the session's closing price (spot).
T (years to expiry) is measured from the session's 4:00 pm close to the expiry's 4:00 pm close,
so it does not depend on when the collector happens to run (tool choice).

Session day: the NYSE trading day whose close has passed (4:15 pm New York time or later),
otherwise the previous trading day. A stock that already has the session is skipped, so the
evening run and the later evening catch-ups only fetch what is still missing.

Evening window (added Dec 2026): chains are only collected between 4:15 pm and 11:30 pm New York
time ON the session day. Overnight and before the open Yahoo rebuilds its option data and serves
chains with almost no open interest and nonsense implied volatilities; six sessions collected
between 1 am and 9 am (2026-11-23, 11-30, 12-01, 12-02, 12-03, 12-07) were broken that way.
Yahoo only serves the current chain, so a session missed in its window cannot be collected later
(the Watchtower backup sync can fill it; see .github/workflows/options_repair.yml).

Open interest is one day old: Yahoo's open interest is the clearing house's count, published once a day
early in the morning, so on the evening of day T it is the count at the end of T-1 (volume, IV and spot
are day T's). In the stored data the day-to-day change in open interest follows the previous day's
volume (rank correlation ~0.4), not the same day's (~0.05). Collecting in the morning would give the
fresher count, but before the open Yahoo's IVs and quotes are broken, so the evening is kept.

Health (added Dec 2026): `--health` (the "Options data health" workflow, every weekday morning) fails
when the last finished session is missing, incomplete or broken, so a missed evening is never silent.

Sanity check (added Dec 2026): each stock's day is compared with that stock's own last 10
sessions; it "looks broken" when total open interest is below 25% of its recent median or the
30-day IV index is more than 3x above or below its recent median. One stock can change for real
(a spin-off, a big expiry), so a single stock is never rejected. But when more than half of the
stocks checked in a run look broken, the whole run is treated as a broken Yahoo snapshot: it stops,
removes what it saved for this session, and the run fails. --find-bad / --quarantine apply the same
test to stored sessions and remove broken ones (see quarantine()). A stock that failed on 5 sessions
in a row (e.g. delisted, or Yahoo stopped serving it) is skipped, so it doesn't make the catch-up
run do the full job; it gets one try on the first session of each week, and is collected again once
it works. --force and --tickers ignore the skip.

Then, as for every other source: junk IVs are filled (options_store.clean_iv), the day is appended
to the stock's file, and the summary gets put/call ratios, average IV, the 30-day IV index
(options_store.ivx) and the GEX levels
(gex.daily_levels, Watchtower's method, using FRED's 3-month T-bill rate).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import gex as G
from . import options_store as OS

NY = ZoneInfo("America/New_York")
MAX_DAYS = 90            # expiries up to 90 days out (Watchtower's setting)
MIN_OI = 5               # contracts with open interest below 5 are dropped (Watchtower's setting)
CLOSE_DONE = dt.time(16, 15)
LAST_COLLECT = dt.time(23, 30)  # no collection after this (Yahoo rebuilds its option data overnight)
NORM_SESSIONS = 10       # sanity check: compare with the stock's own last 10 sessions ...
NORM_MIN = 5             # ... when it has at least 5 of them
OI_FLOOR = 0.25          # reject total open interest below 25% of the recent median
IV_BAND = 3.0            # ... or a 30-day IV index more than 3x above or below the recent median
BROKEN_SHARE = 0.5       # a run where more than half the checked stocks look broken is discarded
BROKEN_MIN = 30          # ... decided once at least 30 stocks have been checked
PAUSE = 1.0              # seconds between stocks, to stay under Yahoo's rate limit (Watchtower used 2)
TRIES = 3
STALL_DAYS = 5           # a stock that failed on 5 sessions in a row is skipped, and tried only once a week
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"
DEFAULT_RATE = 0.045
YEAR_SECONDS = 365 * 24 * 3600


# ---------------------------------------------------------------- dates ---

def trading_days(start: dt.date, end: dt.date) -> list[dt.date]:
    try:
        import pandas_market_calendars as mcal
        return [d.date() for d in mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end).index]
    except Exception:
        return [d.date() for d in pd.bdate_range(start, end)]


def session_day(now: dt.datetime | None = None) -> dt.date:
    """The latest NYSE session whose close (plus 15 minutes) has passed."""
    now = (now or dt.datetime.now(NY)).astimezone(NY)
    days = trading_days(now.date() - dt.timedelta(days=12), now.date())
    if days and days[-1] == now.date() and now.time() < CLOSE_DONE:
        days = days[:-1]
    return days[-1]


def market_open_now(now: dt.datetime | None = None) -> bool:
    """True from 9:25 am to 4:15 pm New York time on a trading day. Yahoo's chain is then
    the live, half-finished day, which must not be saved as the previous session."""
    now = (now or dt.datetime.now(NY)).astimezone(NY)
    if not (dt.time(9, 25) <= now.time() < CLOSE_DONE):
        return False
    return now.date() in trading_days(now.date(), now.date())


def in_collect_window(session: dt.date, now: dt.datetime | None = None) -> bool:
    """True only from 4:15 pm to 11:30 pm New York time on the session day itself. Outside it
    Yahoo's chains are either the live day or the overnight rebuild (near-zero open interest,
    junk IVs), and neither may be saved as the session."""
    now = (now or dt.datetime.now(NY)).astimezone(NY)
    return now.date() == session and CLOSE_DONE <= now.time() < LAST_COLLECT \
        and session in trading_days(session, session)


# ---------------------------------------------------------- sanity check ---

def _total_oi(df: pd.DataFrame) -> pd.Series:
    return df["call_oi"].fillna(0) + df["put_oi"].fillna(0)


def recent_norms(session: dt.date, store=None, summary: pd.DataFrame | None = None) -> dict:
    """Each stock's median total open interest and 30-day IV index over its last NORM_SESSIONS
    stored sessions before `session` (only stocks with at least NORM_MIN of them)."""
    s = OS.read_summary(store=store) if summary is None else summary
    if s.empty:
        return {}
    s = s[s["date"].dt.date < session].sort_values("date")
    s = s.assign(oi=_total_oi(s)).groupby("ticker").tail(NORM_SESSIONS)
    g = s.groupby("ticker").agg(n=("oi", "size"), oi=("oi", "median"), iv=("ivx_30d", "median"))
    g = g[g["n"] >= NORM_MIN]
    return {t: {"oi": r.oi, "iv": r.iv} for t, r in g.iterrows()}


def sanity_problem(row: dict, norm: dict | None) -> str | None:
    """Why one stock's summarised day looks broken, or None if it looks fine."""
    if not norm:
        return None
    oi = float(np.nan_to_num(row.get("call_oi", 0.0))) + float(np.nan_to_num(row.get("put_oi", 0.0)))
    if np.isfinite(norm["oi"]) and norm["oi"] > 0 and oi < OI_FLOOR * norm["oi"]:
        return f"open interest {oi:,.0f} is {oi / norm['oi']:.0%} of its recent median {norm['oi']:,.0f}"
    iv = row.get("ivx_30d")
    if iv is not None and np.isfinite(iv) and np.isfinite(norm["iv"]) and norm["iv"] > 0:
        if not (norm["iv"] / IV_BAND <= iv <= norm["iv"] * IV_BAND):
            return f"30-day IV {iv:.1f} vs recent median {norm['iv']:.1f}"
    return None


def find_bad_sessions(summary: pd.DataFrame | None = None, store=None) -> dict:
    """Stored sessions that look broken as a whole: across stocks, the median of (total open interest
    / that stock's median of its previous NORM_SESSIONS sessions) is below OI_FLOOR, or the median
    IV-index ratio is outside 1/IV_BAND..IV_BAND. Returns {date: reason}. Days that only lack the
    spot price (open interest fine, IV index blank) are not flagged here."""
    s = OS.read_summary(store=store) if summary is None else summary.copy()
    if s.empty:
        return {}
    s = s.sort_values(["ticker", "date"]).assign(oi=_total_oi(s))
    roll = lambda x: x.shift(1).rolling(NORM_SESSIONS, min_periods=NORM_MIN).median()
    s["oi_norm"] = s.groupby("ticker")["oi"].transform(roll)
    s["iv_norm"] = s.groupby("ticker")["ivx_30d"].transform(roll)
    s["oi_ratio"] = s["oi"] / s["oi_norm"].where(s["oi_norm"] > 0)
    s["iv_ratio"] = s["ivx_30d"] / s["iv_norm"].where(s["iv_norm"] > 0)
    g = s.groupby(s["date"].dt.date).agg(oi=("oi_ratio", "median"), iv=("iv_ratio", "median"))
    bad = {}
    for d, r in g.iterrows():
        if np.isfinite(r.oi) and r.oi < OI_FLOOR:
            bad[str(d)] = f"open interest {r.oi:.0%} of normal (median stock)"
        elif np.isfinite(r.iv) and not (1 / IV_BAND <= r.iv <= IV_BAND):
            bad[str(d)] = f"30-day IV {r.iv:.2f}x normal (median stock)"
    return bad


def quarantine(dates, store=None, chain_dir=None, reasons: dict | None = None, log=print,
               tickers=None, record: bool = True) -> dict:
    """Remove whole sessions from the summary and from every per-stock chain file, and record them in
    options_data/quarantine.json. A removed day is simply missing (the app treats it like any other
    gap); the Watchtower backup sync may fill it with a good copy afterwards."""
    days = sorted({dt.date.fromisoformat(str(d)) for d in dates})
    if not days:
        return {"sessions": [], "summary_rows": 0, "chain_files": 0}
    P = OS.paths(store, chain_dir)
    only = {t.upper() for t in tickers} if tickers else None
    rows = 0
    for f in sorted(P["summary"].glob("*.parquet")) if P["summary"].exists() else []:
        old = pd.read_parquet(f)
        keep = ~pd.to_datetime(old["date"]).dt.date.isin(days)
        if only is not None:
            keep |= ~old["ticker"].isin(only)
        if not keep.all():
            rows += int((~keep).sum())
            old[keep].reset_index(drop=True).to_parquet(f, index=False, compression="zstd")
    files = 0
    for f in sorted(P["chains"].glob("*.parquet")) if P["chains"].exists() else []:
        if only is not None and f.stem.upper() not in {OS.asset_name(t)[:-8] for t in only}:
            continue
        old = pd.read_parquet(f)
        keep = ~pd.to_datetime(old["date"]).dt.date.isin(days)
        if not keep.all():
            files += 1
            OS._write(old[keep].reset_index(drop=True), f)
    if not record:
        return {"sessions": [str(d) for d in days], "summary_rows": rows, "chain_files": files}
    qp = P["root"] / "quarantine.json"
    q = json.loads(qp.read_text()) if qp.exists() else {}
    now = dt.datetime.now(NY).isoformat(timespec="minutes")
    for d in days:
        q[str(d)] = {"reason": (reasons or {}).get(str(d), "removed by hand"), "removed": now}
    qp.parent.mkdir(parents=True, exist_ok=True)
    qp.write_text(json.dumps(dict(sorted(q.items())), indent=1))
    log(f"Quarantined {len(days)} sessions ({', '.join(map(str, days))}): "
        f"{rows} summary rows and {files} per-stock chain files changed.")
    return {"sessions": [str(d) for d in days], "summary_rows": rows, "chain_files": files}


def health(now: dt.datetime | None = None, store=None, min_share: float = 0.95, log=print) -> bool:
    """Morning check of the last finished session: is it there, complete and not broken? Safe to run
    at any time (it only reads the stored summary). Returns False (a red X in the workflow) when the
    session is missing, has fewer than `min_share` of the wanted stocks, or fails the sanity check,
    so an evening in which no collection run started inside the window is never silent."""
    now = (now or dt.datetime.now(NY)).astimezone(NY)
    session = session_day(now)
    if in_collect_window(session, now):            # tonight's collection may still be running
        session = trading_days(session - dt.timedelta(days=12), session - dt.timedelta(days=1))[-1]
    uni = OS.universe(store)
    state = load_state(store)
    skip = to_skip(session, state) & set(uni)
    wanted = len(uni) - len(skip)
    have = already_have(session, store) & set(uni)
    s = OS.read_summary(store=store)
    bad = find_bad_sessions(s) if not s.empty else {}
    run = state.get(str(session), {})
    log(f"Session {session}: {len(have)} of {wanted} stocks stored"
        + (f"; last collection run {run['last_run']}" if run.get("last_run") else "; no collection run recorded"))
    ok = True
    if str(session) in bad:
        log(f"BROKEN: {bad[str(session)]}. Run the 'Options data repair' workflow.")
        ok = False
    if wanted and len(have) < min_share * wanted:
        log("MISSING: " + ("no collection run started between 4:15 and 11:30 pm New York time (GitHub started "
                           "the scheduled runs too late), or Yahoo failed. " if not have else "")
            + "Yahoo cannot serve a past day; the 'Options data repair' workflow can fill it from the "
              "Watchtower backup if it has the day.")
        ok = False
    recent = s[s["date"].dt.date >= session - dt.timedelta(days=21)] if not s.empty else s
    days = trading_days(session - dt.timedelta(days=21), session)
    counts = recent.groupby(recent["date"].dt.date)["ticker"].size() if len(recent) else {}
    gaps = [str(d) for d in days if d not in counts or counts[d] < min_share * wanted]
    if gaps:
        log(f"Sessions missing or incomplete in the last 3 weeks: {' '.join(gaps)}")
    broken = [d for d in sorted(bad) if days[0] <= dt.date.fromisoformat(d) <= session]
    if broken:
        log(f"Sessions failing the sanity check in the last 3 weeks: {' '.join(broken)}")
    if ok:
        log("OK.")
    return ok


def watchtower_labels(dates) -> list[str]:
    """Watchtower names a run by the UTC date it started, i.e. the session day or the day after."""
    out = set()
    for d in dates:
        d = dt.date.fromisoformat(str(d))
        out |= {str(d), str(d + dt.timedelta(days=1))}
    return sorted(out)


def years_to_expiry(expiry: str, session: dt.date) -> float:
    close = dt.datetime.combine(session, dt.time(16), NY)
    exp = dt.datetime.combine(dt.date.fromisoformat(expiry), dt.time(16), NY)
    return max((exp - close).total_seconds(), 60) / YEAR_SECONDS


# ----------------------------------------------------------------- rate ---

def risk_free_rate(session: dt.date, store=None) -> float:
    """FRED 3-month T-bill rate on or before the session (cached in options_data/rate.json)."""
    p = OS.paths(store)["root"] / "rate.json"
    cache = json.loads(p.read_text()) if p.exists() else {}
    try:
        import io

        import requests
        raw = pd.read_csv(io.StringIO(requests.get(FRED_URL, timeout=20).text))
        raw.columns = ["date", "rate"]
        raw["rate"] = pd.to_numeric(raw["rate"], errors="coerce") / 100
        raw = raw.dropna()
        raw = raw[pd.to_datetime(raw["date"]).dt.date <= session]
        if len(raw):
            cache = {"date": str(raw["date"].iloc[-1]), "rate": float(raw["rate"].iloc[-1])}
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(cache))
    except Exception as e:
        print(f"FRED rate not available ({e}); using {'the saved rate' if cache else 'the default 4.5%'}.")
    return float(cache.get("rate", DEFAULT_RATE))


# --------------------------------------------------------------- yahoo ---

def fetch_stock(ticker: str, session: dt.date, yf=None) -> pd.DataFrame:
    """One stock's chain for the session, in Yahoo's column names plus is_call/expiry_str/spot/T.
    Raises if Yahoo returns nothing usable."""
    if yf is None:
        import yfinance as yf
    t = yf.Ticker(ticker)
    h = t.history(period="10d", auto_adjust=False)
    if h is None or h.empty:
        raise ValueError("no price history")
    h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
    if h.index[-1].date() < session:
        raise ValueError(f"Yahoo's latest close is {h.index[-1].date()}, not {session} yet")
    spot = float(h.loc[h.index.date == session, "Close"].iloc[-1]) if (h.index.date == session).any() \
        else float(h["Close"].iloc[-1])
    exps = [e for e in (t.options or []) if 0 <= (dt.date.fromisoformat(e) - session).days <= MAX_DAYS]
    if not exps:
        raise ValueError("no option expiries within 90 days")
    parts = []
    for e in exps:
        ch = t.option_chain(e)
        for df, is_call in ((ch.calls, True), (ch.puts, False)):
            if df is not None and len(df):
                parts.append(df.assign(is_call=is_call, expiry_str=e))
    if not parts:
        raise ValueError("empty chain")
    df = pd.concat(parts, ignore_index=True).rename(columns={"impliedVolatility": "iv", "openInterest": "oi"})
    df = df[df["oi"] >= MIN_OI].dropna(subset=["iv", "oi"])
    if df.empty:
        raise ValueError("no contracts with open interest >= 5")
    df["T"] = df["expiry_str"].map(lambda e: years_to_expiry(e, session))
    df["spot"] = spot
    return df


def fetch_with_retries(ticker, session, yf=None, tries=TRIES, sleep=time.sleep):
    err = None
    for k in range(tries):
        try:
            return fetch_stock(ticker, session, yf), None
        except Exception as e:                              # Yahoo throttling, timeouts, missing data
            err = f"{type(e).__name__}: {e}"
            if "not " in str(e) and "yet" in str(e):        # session not published yet: no point retrying now
                break
            sleep(5 * (k + 1) ** 2)
    return None, err


# ------------------------------------------------------------ collector ---

def already_have(session: dt.date, store=None) -> set[str]:
    s = OS.read_summary(store=store)
    if s.empty:
        return set()
    return set(s.loc[s["date"].dt.date == session, "ticker"])


def load_state(store=None) -> dict:
    p = OS.paths(store)["root"] / "collect_state.json"
    return json.loads(p.read_text()) if p.exists() else {}


def stalled(session: dt.date, state: dict, days: int = STALL_DAYS) -> set[str]:
    """Stocks that failed (or were skipped) on each of the last `days` recorded sessions before this one."""
    past = [state[k] for k in sorted(state) if k < str(session)][-days:]
    if len(past) < days:
        return set()
    bad = [set(s.get("failed", {})) | set(s.get("skipped", [])) for s in past]
    return set.intersection(*bad)


def first_session_of_week(session: dt.date) -> bool:
    prev = trading_days(session - dt.timedelta(days=10), session - dt.timedelta(days=1))
    return not prev or prev[-1].isocalendar()[:2] != session.isocalendar()[:2]


def to_skip(session: dt.date, state: dict) -> set[str]:
    """Stalled stocks are not fetched, except for one try on the first session of each week
    (so a stock that works again is picked up within a week)."""
    s = stalled(session, state)
    if first_session_of_week(session):
        today = state.get(str(session), {})
        s &= set(today.get("failed", {})) | set(today.get("skipped", []))   # already had this week's try
    return s


def collect(tickers=None, session=None, force=False, store=None, chain_dir=None, yf=None,
            pause=PAUSE, sleep=time.sleep, log=print, skip_stalled=True,
            enforce_window: bool | None = None, now=None) -> dict:
    """enforce_window: refuse to collect outside in_collect_window (default: only for real Yahoo
    runs, i.e. yf is None). `now` replaces the clock, for tests."""
    session = session or session_day()
    enforce_window = (yf is None) if enforce_window is None else enforce_window
    window = lambda: (not enforce_window) or in_collect_window(session, now)
    uni = [t.upper() for t in (tickers or OS.universe(store))]
    state = load_state(store)
    skip = set() if force or not skip_stalled else to_skip(session, state) & set(uni)
    todo = uni if force else [t for t in uni if t not in already_have(session, store) and t not in skip]
    log(f"Session {session}: {len(uni)} stocks in the list, {len(todo)} still to collect.")
    if skip:
        log(f"Skipped (failed on {STALL_DAYS} sessions in a row; tried again on the first session of the week): "
            f"{' '.join(sorted(skip))}")
    if todo and yf is None and market_open_now():
        log("The market is open: Yahoo's chains are the live day, not a finished session. "
            "Nothing collected; the evening run will do it.")
        return {"session": str(session), "todo": len(todo), "ok": 0, "failed": {}, "skipped": sorted(skip),
                "market_open": True}
    if todo and not window():
        log(f"Outside the collection window (4:15-11:30 pm New York time on {session}). Yahoo's chains are "
            "rebuilt overnight and come back broken, so nothing is collected; this session stays missing "
            "unless the Watchtower backup has it.")
        return {"session": str(session), "todo": len(todo), "ok": 0, "failed": {}, "skipped": sorted(skip),
                "outside_window": True}
    st_path = OS.paths(store)["root"] / "collect_state.json"
    if not todo:
        return {"session": str(session), "todo": 0, "ok": 0, "failed": {}, "skipped": sorted(skip)}
    rate = risk_free_rate(session, store)
    log(f"Risk-free rate (3-month T-bill): {rate:.2%}")
    ok, failed, summ = [], {}, []
    started = time.time()
    norms = recent_norms(session, store)
    checked, looks_broken = [], {}

    def save(ticker, raw):
        """Returns (contracts saved, None). Records whether the day passes the sanity check."""
        raw = raw.assign(ticker=ticker, date=session, source="yahoo")
        ch = OS.clean_iv(OS.normalize_chain(raw, "yahoo"))
        row = OS.summarize(ch, compute_gex=True, rate=rate)
        if ticker in norms:
            checked.append(ticker)
            problem = sanity_problem(row.iloc[0].to_dict() if len(row) else {}, norms[ticker])
            if problem:
                looks_broken[ticker] = problem
        OS.append_stock(ticker, ch, chain_dir=chain_dir, keep="new")
        summ.append(row)
        ok.append(ticker)
        return len(ch), None

    def run_is_broken(final=False):
        n = len(checked)
        return (n >= BROKEN_MIN or (final and n >= 10)) and len(looks_broken) > BROKEN_SHARE * n

    for i, t in enumerate(todo):
        if yf is None and market_open_now():
            log(f"The market opened; stopping. {len(todo) - i} stocks are left for the evening run.")
            break
        if not window():
            log(f"The collection window closed (11:30 pm); stopping. {len(todo) - i} stocks are left out.")
            break
        raw, err = fetch_with_retries(t, session, yf, sleep=sleep)
        if raw is not None:
            n, err = save(t, raw)
        if raw is None or err:
            failed[t] = err
            log(f"  {t}: FAILED - {err}")
        else:
            log(f"  {t}: {n:,} contracts" + (f"  (looks broken: {looks_broken[t]})" if t in looks_broken else ""))
        if run_is_broken():
            break
        if i + 1 < len(todo) and pause:
            sleep(pause)
        if summ and len(summ) % 50 == 0:                    # save progress in case the job is stopped
            OS.upsert_summary(pd.concat(summ, ignore_index=True), store); summ = []
    if failed and not (yf is None and market_open_now()) and window() and not run_is_broken():  # second pass
        log(f"Second try for {len(failed)} stocks after a 60-second pause ...")
        sleep(60)
        for t in list(failed):
            if not window():
                break
            raw, err = fetch_with_retries(t, session, yf, sleep=sleep)
            if raw is not None:
                n, err = save(t, raw)
            if raw is not None and not err:
                del failed[t]
                log(f"  {t}: {n:,} contracts (second try)")
            else:
                failed[t] = err
    if summ:
        OS.upsert_summary(pd.concat(summ, ignore_index=True), store)
    broken = run_is_broken(final=True)
    removed = []
    if broken:
        log(f"BROKEN SNAPSHOT: {len(looks_broken)} of {len(checked)} checked stocks look broken "
            f"(e.g. {next(iter(looks_broken.values()))}). Removing the {len(ok)} stocks this run saved "
            f"for {session}.")
        quarantine([session], store, chain_dir, tickers=ok, record=False, log=log)
        removed = sorted(ok)          # kept apart from `failed`, so they never count towards a stall
        ok.clear()
    P = OS.paths(store)
    if ok:
        P["universe"].parent.mkdir(parents=True, exist_ok=True)
        P["universe"].write_text("\n".join(sorted(set(uni) | set(ok))) + "\n")
    have = already_have(session, store) & set(uni)
    state[str(session)] = {"stocks": len(uni), "collected": len(have), "failed": failed, "skipped": sorted(skip),
                           "last_run": dt.datetime.now(NY).isoformat(timespec="minutes"),
                           **({"broken_snapshot": len(looks_broken), "removed": removed} if broken else {}),
                           "minutes": round((time.time() - started) / 60, 1)}
    state = dict(sorted(state.items())[-30:])                # keep the last 30 sessions
    st_path.parent.mkdir(parents=True, exist_ok=True)
    st_path.write_text(json.dumps(state, indent=1))
    log(f"Session {session}: {len(have)} of {len(uni)} stocks collected "
        f"({len(ok)} this run, {len(failed)} failed, {len(skip)} skipped) in {state[str(session)]['minutes']} minutes.")
    return {"session": str(session), "todo": len(todo), "ok": len(ok), "failed": failed, "skipped": sorted(skip),
            "collected": len(have), "stocks": len(uni), "broken": broken}


def fred_rates() -> pd.Series:
    """The whole FRED 3-month T-bill series (decimal), indexed by date."""
    import io

    import requests
    raw = pd.read_csv(io.StringIO(requests.get(FRED_URL, timeout=30).text))
    raw.columns = ["date", "rate"]
    raw["rate"] = pd.to_numeric(raw["rate"], errors="coerce") / 100
    return raw.dropna().set_index(pd.to_datetime(raw.dropna()["date"]))["rate"]


def recompute_walls(store=None, chain_dir=None, rates_file=None, log=print) -> int:
    """Put the walls of every past summary day at strikes (README "GEX levels"), using the
    stored chain of that stock and day. Flip and total GEX are left as they are."""
    P = OS.paths(store)
    try:
        if rates_file:                                   # a saved DGS3MO series (columns date, rate)
            rf = pd.read_parquet(rates_file) if str(rates_file).endswith(".parquet") else pd.read_csv(rates_file)
            rates = rf.set_index(pd.to_datetime(rf["date"]))["rate"].astype(float).sort_index()
        else:
            rates = fred_rates()
    except Exception as e:
        log(f"FRED not reachable ({e}); using 4.5% for every day.")
        rates = pd.Series(dtype=float)

    def rate_on(d):
        r = rates[rates.index <= pd.Timestamp(d)]
        return float(r.iloc[-1]) if len(r) else DEFAULT_RATE

    files = sorted(P["summary"].glob("*.parquet"))
    summ = pd.concat([pd.read_parquet(f).assign(_file=f.name) for f in files], ignore_index=True)
    for c in OS.SUMMARY_COLS:
        if c not in summ:
            summ[c] = np.nan
    summ["date"] = pd.to_datetime(summ["date"]).dt.date
    summ["wall_method"] = summ["wall_method"].astype(object)
    todo = summ[summ["wall_method"].astype(str) != "strike"]
    log(f"{len(todo):,} stock-days to recompute ({todo['ticker'].nunique()} stocks).")
    cols = ["call_wall_price", "call_wall_gex", "put_wall_price", "put_wall_gex"]
    done = 0
    for i, (t, rows) in enumerate(todo.groupby("ticker")):
        try:
            ch = OS.read_chain(t, chain_dir=chain_dir)
        except Exception as e:
            log(f"  {t}: chain not available ({e})"); continue
        ch["date"] = pd.to_datetime(ch["date"]).dt.date
        by_day = dict(tuple(ch.groupby("date")))
        for ix, row in rows.iterrows():
            g = by_day.get(row["date"])
            if g is None or not np.isfinite(row["spot"]):
                continue
            w = G.strike_walls(G._filtered(g), float(row["spot"]), rate_on(row["date"]))
            for c in cols:
                summ.at[ix, c] = w[c]
            summ.at[ix, "wall_method"] = "strike"
            done += 1
        if (i + 1) % 50 == 0:
            log(f"  {i + 1} stocks done")
    for name, part in summ.groupby("_file"):
        part = part.drop(columns="_file")[OS.SUMMARY_COLS].sort_values(["date", "ticker"]).reset_index(drop=True)
        part.to_parquet(P["summary"] / name, index=False, compression="zstd")
    log(f"Walls recomputed at strikes for {done:,} stock-days.")
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--session", help="YYYY-MM-DD (default: the latest finished session)")
    ap.add_argument("--force", action="store_true", help="collect even stocks that already have the session")
    ap.add_argument("--check", action="store_true", help="only print how many stocks still need the session")
    ap.add_argument("--min-share", type=float, default=0.95,
                    help="with --check-complete: fail unless this share of stocks has the session")
    ap.add_argument("--check-complete", action="store_true")
    ap.add_argument("--recompute-walls", action="store_true",
                    help="one-off: put the walls of all past summary days at strikes")
    ap.add_argument("--rates-file", help="with --recompute-walls: saved FRED DGS3MO series instead of FRED")
    ap.add_argument("--find-bad", action="store_true", help="list stored sessions that fail the sanity check")
    ap.add_argument("--health", action="store_true",
                    help="fail unless the last finished session is stored, complete and not broken")
    ap.add_argument("--quarantine", nargs="*", metavar="DATE",
                    help="remove these sessions (none given: every session --find-bad lists) from the summary "
                         "and the per-stock files; prints labels=... for the Watchtower backup sync")
    a = ap.parse_args(argv)
    if a.health:
        return 0 if health() else 1
    if a.find_bad:
        bad = find_bad_sessions()
        for d, why in bad.items():
            print(f"{d}: {why}")
        print(f"{len(bad)} broken sessions." if bad else "No broken sessions.")
        return 0
    if a.quarantine is not None:
        reasons = find_bad_sessions()
        dates = a.quarantine or sorted(reasons)
        quarantine(dates, reasons=reasons)
        print(f"labels={' '.join(watchtower_labels(dates))}")
        return 0
    if a.recompute_walls:
        recompute_walls(rates_file=a.rates_file)
        return 0
    session = dt.date.fromisoformat(a.session) if a.session else session_day()
    uni = [t.upper() for t in (a.tickers or OS.universe())]
    if a.check and market_open_now():
        print("todo=0")
        print("The market is open; the chains will be collected after the close.")
        return 0
    if a.check and not in_collect_window(session):
        print("todo=0")
        print(f"Outside the collection window (4:15-11:30 pm New York time on {session}); nothing is collected.")
        return 0
    if a.check or a.check_complete:
        have = already_have(session) & set(uni)
        skip = set() if a.tickers else (to_skip(session, load_state()) & set(uni)) - have
        wanted = len(uni) - len(skip)
        print(f"todo={wanted - len(have)}")
        print(f"Session {session}: {len(have)} of {wanted} stocks collected"
              f"{f' ({len(skip)} stalled stocks skipped: ' + ' '.join(sorted(skip)) + ')' if skip else ''}.")
        if a.check_complete and len(have) < a.min_share * wanted:
            missing = sorted(set(uni) - have - skip)
            print(f"Missing: {' '.join(missing[:60])}{' ...' if len(missing) > 60 else ''}")
            return 1
        return 0
    r = collect(uni, session, a.force, skip_stalled=not a.tickers)
    return 2 if r.get("broken") else 0


if __name__ == "__main__":
    sys.exit(main())
