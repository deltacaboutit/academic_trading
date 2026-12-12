"""Daily option-chain collector, tested against a stand-in for Yahoo Finance built from stored chains."""
import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atrade import collect_chains as CC
from atrade import gex as G
from atrade import options_store as OS

SESSION = dt.date(2026, 10, 19)


def yahoo_like(n_exp=4, spot=100.0, seed=0):
    """Calls and puts in Yahoo's column layout for a few expiries."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n_exp):
        e = (SESSION + dt.timedelta(days=4 + 7 * k)).isoformat()
        K = np.arange(70, 131, 5.0)
        mk = lambda: pd.DataFrame({"contractSymbol": "X", "strike": K, "lastPrice": 1.0, "bid": 0.9, "ask": 1.1,
                                   "volume": rng.integers(0, 500, len(K)).astype(float),
                                   "openInterest": rng.integers(0, 3000, len(K)),
                                   "impliedVolatility": np.r_[1e-5, np.full(len(K) - 2, 0.3), 0.35]})
        out[e] = SimpleNamespace(calls=mk(), puts=mk())
    out[(SESSION + dt.timedelta(days=200)).isoformat()] = None        # beyond 90 days: must not be fetched
    return out


class FakeYF:
    def __init__(self, chains, fail=(), stale=(), session=SESSION):
        self.chains, self.fail, self.stale, self.calls = chains, set(fail), set(stale), []
        self.session = session

    def Ticker(self, t):
        yf = self
        class T:
            options = tuple(sorted(yf.chains))
            def history(self, period=None, auto_adjust=False):
                if t in yf.fail:
                    raise ConnectionError("Too Many Requests")
                last = yf.session - dt.timedelta(days=1) if t in yf.stale else yf.session
                idx = pd.bdate_range(end=last, periods=5)
                return pd.DataFrame({"Close": np.linspace(96, 100, 5)}, index=idx)
            def option_chain(self, e):
                yf.calls.append((t, e))
                assert yf.chains[e] is not None, "fetched an expiry beyond 90 days"
                return yf.chains[e]
        return T()


def test_session_day_waits_for_the_close():
    ny = CC.NY
    assert CC.session_day(dt.datetime(2026, 10, 21, 15, 0, tzinfo=ny)) == dt.date(2026, 10, 20)
    assert CC.session_day(dt.datetime(2026, 10, 21, 16, 30, tzinfo=ny)) == dt.date(2026, 10, 21)
    assert CC.session_day(dt.datetime(2026, 10, 24, 12, 0, tzinfo=ny)) == dt.date(2026, 10, 23)   # Saturday
    pytest.importorskip("pandas_market_calendars")   # the holiday check needs the real NYSE calendar
    assert CC.session_day(dt.datetime(2026, 11, 26, 18, 0, tzinfo=ny)) == dt.date(2026, 11, 25)   # Thanksgiving


def test_years_to_expiry_counts_from_the_session_close():
    assert CC.years_to_expiry("2026-10-20", SESSION) == pytest.approx(1 / 365)


def test_collect_saves_chain_summary_and_skips_done(tmp_path, monkeypatch):
    monkeypatch.setattr(CC, "risk_free_rate", lambda s, store=None: 0.04)
    yf = FakeYF(yahoo_like(), fail={"BAD"}, stale={"LATE"})
    log = []
    r = CC.collect(["AAA", "BAD", "LATE"], SESSION, store=tmp_path, chain_dir=tmp_path / "chains", yf=yf,
                   sleep=lambda s: None, log=log.append)
    assert r["ok"] == 1 and set(r["failed"]) == {"BAD", "LATE"} and "not 2026-10-19 yet" in r["failed"]["LATE"]
    ch = OS.read_chain("AAA", chain_dir=tmp_path / "chains", download=False)
    assert (ch["oi"] >= 5).all() and (ch["date"] == SESSION).all() and (ch["source"] == "yahoo").all()
    assert ch["expiry_str"].nunique() == 4                                  # the 200-day expiry was not fetched
    assert ch["iv_filled"].any() and (ch["iv"] > 0.01).all()                # Yahoo's 0.00001 IV was filled
    s = OS.read_summary(store=tmp_path)
    assert list(s["ticker"]) == ["AAA"] and s["spot"].iloc[0] == 100 and np.isfinite(s["gex_total"].iloc[0])
    assert s["gex_source"].iloc[0] == "computed" and np.isfinite(s["pc_volume"].iloc[0])
    st = __import__("json").loads((tmp_path / "collect_state.json").read_text())
    assert st[str(SESSION)]["collected"] == 1 and "BAD" in st[str(SESSION)]["failed"]
    # a catch-up run only fetches what is missing
    yf2 = FakeYF(yahoo_like())
    r2 = CC.collect(["AAA", "BAD", "LATE"], SESSION, store=tmp_path, chain_dir=tmp_path / "chains", yf=yf2,
                    sleep=lambda s: None, log=log.append)
    assert r2["todo"] == 2 and r2["ok"] == 2 and {t for t, _ in yf2.calls} == {"BAD", "LATE"}
    assert CC.collect(["AAA", "BAD", "LATE"], SESSION, store=tmp_path, yf=yf2, log=log.append)["todo"] == 0


def test_walls_are_strikes_and_flip_from_the_profile():
    """Walls sit on real strikes (largest call GEX / most negative put GEX); the flip lies between them."""
    K = np.r_[np.arange(80, 100, 5.0), np.arange(105, 125, 5.0)]
    oi = np.where(K == 110, 9000, np.where(K == 90, 7000, 1000.0))
    c = pd.DataFrame({"strike": K, "is_call": K > 100, "iv": 0.3, "oi": oi, "T": 20 / 365})
    lv = G.daily_levels(c, 100.0, 0.04)
    assert lv["call_wall_price"] == 110 and lv["put_wall_price"] == 90 and lv["wall_method"] == "strike"
    assert lv["call_wall_gex"] > 0 > lv["put_wall_gex"]
    assert 90 < lv["gex_flip"] < 110


def test_no_collection_while_the_market_is_open():
    ny = CC.NY
    assert CC.market_open_now(dt.datetime(2026, 10, 21, 11, 0, tzinfo=ny))
    assert not CC.market_open_now(dt.datetime(2026, 10, 21, 8, 30, tzinfo=ny))
    assert not CC.market_open_now(dt.datetime(2026, 10, 21, 16, 30, tzinfo=ny))
    assert not CC.market_open_now(dt.datetime(2026, 10, 24, 11, 0, tzinfo=ny))     # Saturday


def _state(days, failed_by_day):
    return {d.isoformat(): {"failed": {t: "ValueError: no price history" for t in failed_by_day(i)}}
            for i, d in enumerate(days)}


def test_stock_that_failed_five_sessions_in_a_row_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(CC, "risk_free_rate", lambda s, store=None: 0.04)
    session = dt.date(2026, 10, 21)                                         # a Wednesday: not a retry day
    past = CC.trading_days(dt.date(2026, 10, 14), dt.date(2026, 10, 20))   # the 5 sessions before it
    state = _state(past, lambda i: ["DEAD"] + (["SICK"] if i > 0 else []))  # SICK failed only 4 in a row
    (tmp_path / "collect_state.json").write_text(CC.json.dumps(state))
    assert CC.stalled(session, state) == {"DEAD"}
    yf = FakeYF(yahoo_like(), fail={"DEAD", "SICK"}, session=session)
    r = CC.collect(["AAA", "DEAD", "SICK"], session, store=tmp_path, chain_dir=tmp_path / "chains", yf=yf,
                   sleep=lambda s: None, log=lambda m: None)
    assert r["skipped"] == ["DEAD"] and set(r["failed"]) == {"SICK"}
    assert all(t != "DEAD" for t, _ in yf.calls)
    saved = CC.load_state(tmp_path)[session.isoformat()]
    assert saved["skipped"] == ["DEAD"]                                     # keeps the streak going
    assert CC.stalled(session + dt.timedelta(days=1), CC.load_state(tmp_path)) == {"DEAD", "SICK"}  # 5th miss


def test_stalled_stock_gets_one_try_on_the_first_session_of_the_week(tmp_path, monkeypatch):
    monkeypatch.setattr(CC, "risk_free_rate", lambda s, store=None: 0.04)
    monday = dt.date(2026, 10, 26)
    past = CC.trading_days(dt.date(2026, 10, 19), dt.date(2026, 10, 23))
    (tmp_path / "collect_state.json").write_text(CC.json.dumps(_state(past, lambda i: ["DEAD"])))
    run = lambda: CC.collect(["DEAD"], monday, store=tmp_path, chain_dir=tmp_path / "chains",
                             yf=FakeYF(yahoo_like(), fail={"DEAD"}, session=monday), sleep=lambda s: None, log=lambda m: None)
    first = run()
    assert first["skipped"] == [] and set(first["failed"]) == {"DEAD"}      # the weekly try
    assert run()["skipped"] == ["DEAD"]                                     # the catch-up runs don't retry it
    assert run()["skipped"] == ["DEAD"]


def test_force_and_explicit_tickers_ignore_the_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(CC, "risk_free_rate", lambda s, store=None: 0.04)
    session = dt.date(2026, 10, 21)
    past = CC.trading_days(dt.date(2026, 10, 14), dt.date(2026, 10, 20))
    (tmp_path / "collect_state.json").write_text(CC.json.dumps(_state(past, lambda i: ["DEAD"])))
    kw = dict(store=tmp_path, chain_dir=tmp_path / "chains", sleep=lambda s: None, log=lambda m: None)
    assert CC.collect(["DEAD"], session, yf=FakeYF(yahoo_like(), session=session), **kw)["skipped"] == ["DEAD"]
    assert CC.collect(["DEAD"], session, force=True, yf=FakeYF(yahoo_like(), session=session), **kw)["ok"] == 1
    (tmp_path / "chains").mkdir(exist_ok=True)
    for f in tmp_path.glob("summary/*"): f.unlink()                         # so DEAD needs the session again
    r = CC.collect(["DEAD"], session, yf=FakeYF(yahoo_like(), session=session), skip_stalled=False, **kw)
    assert r["ok"] == 1 and r["skipped"] == []


# ---- evening window, sanity check and quarantine (Dec 2026) ----------------------------------

def test_collection_only_in_the_evening_of_the_session_day():
    ny, s = CC.NY, dt.date(2026, 10, 21)
    assert CC.in_collect_window(s, dt.datetime(2026, 10, 21, 16, 30, tzinfo=ny))
    assert CC.in_collect_window(s, dt.datetime(2026, 10, 21, 23, 0, tzinfo=ny))
    assert not CC.in_collect_window(s, dt.datetime(2026, 10, 21, 23, 45, tzinfo=ny))   # too late
    assert not CC.in_collect_window(s, dt.datetime(2026, 10, 22, 1, 15, tzinfo=ny))    # overnight rebuild
    assert not CC.in_collect_window(s, dt.datetime(2026, 10, 22, 7, 15, tzinfo=ny))    # next morning
    assert not CC.in_collect_window(s, dt.datetime(2026, 10, 21, 15, 0, tzinfo=ny))    # market still open
    assert not CC.in_collect_window(dt.date(2026, 10, 24), dt.datetime(2026, 10, 24, 18, 0, tzinfo=ny))  # Saturday


def test_collect_refuses_outside_the_window(tmp_path, monkeypatch):
    monkeypatch.setattr(CC, "risk_free_rate", lambda s, store=None: 0.04)
    yf = FakeYF(yahoo_like())
    late = dt.datetime(2026, 10, 20, 2, 0, tzinfo=CC.NY)           # 2 am after the 2026-10-19 session
    r = CC.collect(["AAA"], SESSION, store=tmp_path, chain_dir=tmp_path / "chains", yf=yf,
                   sleep=lambda s: None, log=lambda m: None, enforce_window=True, now=late)
    assert r.get("outside_window") and r["ok"] == 0 and yf.calls == []
    ok = dt.datetime(2026, 10, 19, 18, 0, tzinfo=CC.NY)
    r = CC.collect(["AAA"], SESSION, store=tmp_path, chain_dir=tmp_path / "chains", yf=yf,
                   sleep=lambda s: None, log=lambda m: None, enforce_window=True, now=ok)
    assert r["ok"] == 1


def _history(store, tickers, oi, iv=np.nan, days=12, end=SESSION):
    dates = CC.trading_days(end - dt.timedelta(days=30), end - dt.timedelta(days=1))[-days:]
    rows = [{"date": d, "ticker": t, "spot": 100.0, "call_oi": oi / 2, "put_oi": oi / 2, "ivx_30d": iv,
             "source": "yahoo"} for d in dates for t in tickers]
    OS.upsert_summary(pd.DataFrame(rows), store)
    return dates


def test_a_run_where_most_stocks_look_broken_is_discarded(tmp_path, monkeypatch):
    monkeypatch.setattr(CC, "risk_free_rate", lambda s, store=None: 0.04)
    tickers = [f"T{i:02d}" for i in range(12)]
    _history(tmp_path, tickers, oi=1e8)                            # normal open interest far above today's
    r = CC.collect(tickers, SESSION, store=tmp_path, chain_dir=tmp_path / "chains", yf=FakeYF(yahoo_like()),
                   sleep=lambda s: None, log=lambda m: None)
    assert r["broken"] and r["ok"] == 0
    s = OS.read_summary(store=tmp_path)
    assert (s["date"].dt.date == SESSION).sum() == 0               # nothing of the broken run is kept
    assert OS.read_chain("T00", chain_dir=tmp_path / "chains", download=False).empty
    st = CC.load_state(tmp_path)[str(SESSION)]
    assert st["broken_snapshot"] == 12 and st["failed"] == {}      # never counts towards a stall


def test_one_stock_changing_for_real_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(CC, "risk_free_rate", lambda s, store=None: 0.04)
    tickers = [f"T{i:02d}" for i in range(12)]
    _history(tmp_path, tickers, oi=10)                             # today's open interest is normal or higher
    _history(tmp_path, ["HON"], oi=1e8)                            # ... except one stock whose OI fell for real
    r = CC.collect(tickers + ["HON"], SESSION, store=tmp_path, chain_dir=tmp_path / "chains",
                   yf=FakeYF(yahoo_like()), sleep=lambda s: None, log=lambda m: None)
    assert not r["broken"] and r["ok"] == 13


def test_find_bad_sessions_and_quarantine(tmp_path):
    tickers = [f"T{i:02d}" for i in range(8)]
    dates = _history(tmp_path, tickers, oi=50_000, iv=40.0, days=14)
    bad_oi, bad_iv = dates[-3], dates[-1]
    s = OS.read_summary(store=tmp_path)
    s.loc[s["date"].dt.date == bad_oi, ["call_oi", "put_oi"]] = 150.0
    s.loc[s["date"].dt.date == bad_iv, "ivx_30d"] = 4.0
    s.loc[(s["date"].dt.date == dates[-2]) & (s["ticker"] == "T00"), ["call_oi", "put_oi"]] = 10.0  # one stock only
    for f in (tmp_path / "summary").glob("*"): f.unlink()
    OS.upsert_summary(s.assign(date=s["date"].dt.date), tmp_path)
    bad = CC.find_bad_sessions(store=tmp_path)
    assert set(bad) == {str(bad_oi), str(bad_iv)}
    # per-stock chain files with the bad days in them
    chains = tmp_path / "chains"
    for t in tickers[:2]:
        ch = pd.DataFrame({"date": dates, "ticker": t, "spot": 100.0, "expiry_str": "2026-12-18", "strike": 100.0,
                           "is_call": True, "iv": 0.3, "oi": 10.0})
        OS.append_stock(t, ch, chain_dir=chains)
    r = CC.quarantine(sorted(bad), tmp_path, chains, reasons=bad, log=lambda m: None)
    assert r["summary_rows"] == 2 * len(tickers) and r["chain_files"] == 2
    left = OS.read_summary(store=tmp_path)["date"].dt.date
    assert bad_oi not in set(left) and bad_iv not in set(left) and dates[-2] in set(left)
    assert set(OS.read_chain("T00", chain_dir=chains, download=False)["date"]) == set(dates) - {bad_oi, bad_iv}
    q = CC.json.loads((tmp_path / "quarantine.json").read_text())
    assert set(q) == set(bad) and "open interest" in q[str(bad_oi)]["reason"]
    assert CC.watchtower_labels(["2026-11-23"]) == ["2026-11-23", "2026-11-24"]


def test_health_check_fails_on_missing_or_broken_sessions(tmp_path):
    tickers = [f"T{i:02d}" for i in range(8)]
    (tmp_path / "universe.txt").write_text("\n".join(tickers) + "\n")
    morning = lambda d: dt.datetime.combine(d, dt.time(9, 30), CC.NY)
    dates = _history(tmp_path, tickers, oi=50_000, iv=40.0, days=14)
    last = dates[-1]
    nxt = CC.trading_days(last + dt.timedelta(days=1), last + dt.timedelta(days=7))[0]
    assert CC.health(morning(nxt), tmp_path, log=lambda m: None)                       # complete and fine
    after = CC.trading_days(nxt + dt.timedelta(days=1), nxt + dt.timedelta(days=7))[0]
    assert not CC.health(morning(after), tmp_path, log=lambda m: None)                 # `nxt` was never collected
    s = OS.read_summary(store=tmp_path)
    s.loc[s["date"].dt.date == last, ["call_oi", "put_oi"]] = 100.0                    # a broken snapshot
    for f in (tmp_path / "summary").glob("*"): f.unlink()
    OS.upsert_summary(s.assign(date=s["date"].dt.date), tmp_path)
    msgs = []
    assert not CC.health(morning(nxt), tmp_path, log=msgs.append)
    assert any(m.startswith("BROKEN") for m in msgs)
