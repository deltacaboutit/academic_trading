"""Train the three indicators across many stocks and prove how well they work,
out of sample.

Because true tops and bottoms are rare, the models are **pooled**: the clues and
labels of many stocks are stacked together, one model is fitted on the history
before ONE calendar cut date (the same date for every stock, about 2019 by
default), and it is tested on and after that date - history the model never saw
while training. The last 40 trading days before the cut (20 for continuation)
are dropped from training ("purged"), because their labels look past the cut.
This is a walk-forward test, the honest way to judge a forecasting rule.

**Candidate days.** A top is, by definition, a close higher than the previous 10
closes (and the next 10). The first half is already known on the day, so a model
judged on *all* days looks brilliant just by spotting "today is a fresh 10-day
high" - that is the label's definition, not a forecast. The top model is
therefore trained and judged only on days at a fresh 10-day closing high, and
the bottom model only on fresh 10-day lows. The question it answers is: "given a
fresh 10-day high, will it turn out to be the top?".

What we report for the tops and bottoms models, always next to a **trivial
baseline** (close / highest of the previous 10 closes; lowest / close for
bottoms) scored on the very same test days:

* **base rate** - the share of candidate days that really were tops (or bottoms);
* **AUC** - a 0.5-to-1 score of how well the probability ranks real tops above
  the rest (0.5 = no skill, 1 = perfect);
* **hit rate / lift** - flag the 20%, 10% or 5% of days with the highest score:
  how many were really tops, and how many times the base rate that is.

For the continuation model the baseline is the untrained counter-trend pressure
gauge.

Run it from the command line to fit the final models on all available history
and save them for the app to use::

    ATRADE_OFFLINE=1 python -m atrade.forward_backtest --save        # all stocks (full universe)
    ATRADE_OFFLINE=1 python -m atrade.forward_backtest --limit 40    # quick scorecard on 40 stocks, no save
    ATRADE_OFFLINE=1 python -m atrade.forward_backtest --tickers AAPL MSFT JPM XOM

--save refits on the WHOLE universe by default (the models the app ships must
see every stock); without --save the run defaults to 120 stocks for a quick
scorecard. Pass --limit N to override either default.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from . import data as D
from . import forward_features as FF
from . import forward_labels as FL
from . import forward_model as M
from . import sectors as S
from .cleaning import clean
from .config import DEFAULTS
from .trend import trend_state


def _universe(limit: int | None = None) -> list[str]:
    from .config import ROOT
    p = ROOT / "options_data" / "universe.txt"
    names = [x.strip().upper() for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    names = [n for n in names if n not in S.SECTOR_ETFS and n not in ("SPY", "QQQ", "IWM")]
    return names[:limit] if limit else names


def _tb_kw(label_kw: dict) -> dict:
    return {k: v for k, v in (label_kw or {}).items() if k in ("window", "drop_atr", "horizon", "atr_w")}


def _cont_kw(label_kw: dict) -> dict:
    return {k: v for k, v in (label_kw or {}).items() if k in ("barrier_atr", "horizon", "atr_w")}


def _purges(label_kw: dict | None) -> tuple[int, int, int]:
    """``(window, purge_tb, purge_cont)``: how many trading days before the cut
    a training row must stop so that its label window does not reach past the
    cut. A top/bottom label looks ``max(window, horizon)`` days ahead; a
    continuation label looks ``horizon`` days ahead."""
    kw = label_kw or {}
    window = int(kw.get("window", 10))
    purge_tb = max(window, int(kw.get("horizon", 40)))
    purge_c = int(kw.get("horizon", 20))
    return window, purge_tb, purge_c


def calendar_cut(tickers: list[str], split_frac: float = 0.7) -> pd.Timestamp:
    """ONE calendar cut date for every stock: the trading date at ``split_frac``
    of the union of all the stocks' trading dates (about 2019 with the full
    universe). Splitting each stock at a fraction of its *own* history would put
    the same market events (2020, 2022) in training for late-listed stocks and in
    the test for long-history ones, leaking the test period into training."""
    dates = set()
    for t in tickers:
        try:
            raw = D.repo_prices(t)
        except Exception:
            raw = None
        if raw is not None and len(raw):
            dates.update(pd.DatetimeIndex(raw.index).normalize())
    if not dates:
        raise ValueError("no price data to choose a calendar cut from")
    u = np.array(sorted(dates))
    return pd.Timestamp(u[min(int(len(u) * split_frac), len(u) - 1)])


def build_samples(ticker: str, s: dict, sector_closes: dict, spy: pd.Series,
                  label_kw: dict | None = None, sector_cut=None, full_feats: bool = False):
    """Return a dict of aligned feature tables and labels for one stock, trimmed
    to the days whose labels are known (no peeking). Returns ``None`` when the
    stock cannot be loaded or is too short.

    ``sector_cut`` (a date): for the walk-forward test, the stock's sector fund is
    chosen from its price history *before* this date only, so the choice uses no
    test-period data. ``None`` uses the whole history. With ``full_feats`` the
    dict also carries ``feats_full``, built with the whole-history sector choice:
    that is what the final ``--save`` fit uses, and is fine there because the
    shipped model is fitted "as of today", when the whole history is the past.
    """
    label_kw = label_kw or {}
    try:
        raw = D.repo_prices(ticker)
        if raw is None or len(raw) < 600:
            return None
        df, _, _ = clean(raw, s)
    except Exception:
        return None
    if len(df) < 600:
        return None
    close = df["Close"].to_numpy(float)
    state = trend_state(close, s)
    # options data is daily and only recent; include when present
    try:
        gex = D.load_gex(ticker, df.index)
    except Exception:
        gex = None
    try:
        sent = D.load_sentiment(ticker, df.index, int(s.get("history_years", 20)))
    except Exception:
        sent = {}

    def _feats(asg):
        etf = sector_closes.get(asg["etf"]) if asg["etf"] else None
        return FF.build_features(df, ticker, gex=gex, sentiment=sent,
                                 sector_etf_close=etf, market_close=spy)

    if sector_cut is not None:
        past = df["Close"][df.index < pd.Timestamp(sector_cut)]
        asg = S.assign_sector(ticker, past, sector_closes=sector_closes)
    else:
        asg = S.assign_sector(ticker, df["Close"], sector_closes=sector_closes)
    feats = _feats(asg)
    feats_full = None
    if full_feats:
        # Final fit: whole-history sector choice ("today" view), reusing the
        # walk-forward table when the choice is the same.
        asg_full = asg if sector_cut is None else S.assign_sector(ticker, df["Close"],
                                                                   sector_closes=sector_closes)
        feats_full = feats if asg_full["etf"] == asg["etf"] else _feats(asg_full)

    is_top, is_bot, last_tb = FL.label_tops_bottoms(df, **_tb_kw(label_kw))
    cont, last_c = FL.label_continuation(df, state, **_cont_kw(label_kw))
    window = int(label_kw.get("window", 10))
    cand_top, cand_bot = FL.candidate_days(df, window)
    base_top, base_bot = FL.prior_extreme_ratio(df, window)
    cont_feats = M.continuation_features(feats, state)
    out = {
        "ticker": ticker, "index": df.index, "feats": feats, "cont_feats": cont_feats,
        "is_top": is_top, "is_bottom": is_bot, "cont": cont,
        "cand_top": cand_top, "cand_bottom": cand_bot,
        "base_top": base_top, "base_bottom": base_bot,
        "last_tb": last_tb, "last_c": last_c, "n": len(df),
        "sector_etf": asg["etf"],
    }
    if full_feats:
        out["feats_full"] = feats_full
        out["cont_feats_full"] = (cont_feats if feats_full is feats
                                  else M.continuation_features(feats_full, state))
    return out


def _cont_baseline(C: np.ndarray, cont_cols: list[str]) -> np.ndarray:
    """Trivial baseline for the continuation model: the untrained counter-trend
    pressure (the average of the ``counter_*`` clues, i.e. the app's pressure
    gauge turned against the trend)."""
    idx = [i for i, c in enumerate(cont_cols) if c.startswith("counter_")]
    if not idx:
        return np.full(len(C), np.nan)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(C[:, idx], axis=1)


def _stack(samples: list[dict], cut_date=None, label_kw: dict | None = None,
           use_full: bool = False):
    """Stack per-stock tables into pooled train / test matrices.

    ``cut_date``: one calendar date for every stock. Test rows are days on or
    after it. Training rows are days before it whose label window ends before
    it too: the last ``max(window, horizon)`` (tops/bottoms) or ``horizon``
    (continuation) trading days before the cut are purged, because their labels
    look into the test period. ``cut_date=None`` puts every known row into
    training (the final fit) and leaves the test empty.

    Tops are trained and tested only on *candidate* days (a fresh
    ``window``-day closing high), bottoms only on fresh ``window``-day lows; see
    :func:`atrade.forward_labels.candidate_days`.

    ``use_full`` uses the whole-history sector features (final fit only)."""
    _, purge_tb, purge_c = _purges(label_kw)
    fkey, ckey = ("feats_full", "cont_feats_full") if use_full else ("feats", "cont_feats")
    feat_cols = None
    cont_cols = None
    for sm in samples:
        if sm is None:
            continue
        feat_cols = list(sm[fkey].columns)
        cont_cols = list(sm[ckey].columns)
        break
    keys = ("Xtop", "ytop", "btop", "Xbot", "ybot", "bbot", "Xcont", "ycont", "bcont")
    tr = {k: [] for k in keys}
    te = {k: [] for k in keys}
    for sm in samples:
        if sm is None:
            continue
        n = sm["n"]
        if cut_date is None:
            k = n
        else:
            k = int(np.searchsorted(pd.DatetimeIndex(sm["index"]).values,
                                    np.datetime64(pd.Timestamp(cut_date)), side="left"))
        F = sm[fkey].reindex(columns=feat_cols).to_numpy(float)
        C = sm[ckey].reindex(columns=cont_cols).to_numpy(float)
        for nm, y, cand, base in (("top", sm["is_top"], sm["cand_top"], sm["base_top"]),
                                  ("bot", sm["is_bottom"], sm["cand_bottom"], sm["base_bottom"])):
            known = np.isfinite(y) & cand
            known[sm["last_tb"] + 1:] = False
            tr_mask = known.copy(); tr_mask[max(k - purge_tb, 0) if cut_date is not None else n:] = False
            te_mask = known.copy(); te_mask[:k] = False
            for d, m in ((tr, tr_mask), (te, te_mask)):
                d[f"X{nm}"].append(F[m]); d[f"y{nm}"].append(y[m]); d[f"b{nm}"].append(base[m])
        # continuation: resolved days only (continue vs reverse); label 1 = reverse
        cont = sm["cont"]
        resolved = np.isfinite(cont) & (cont != FL.STALL)
        resolved[sm["last_c"] + 1:] = False
        yc = (cont == FL.REVERSE).astype(float)
        tr_mask = resolved.copy(); tr_mask[max(k - purge_c, 0) if cut_date is not None else n:] = False
        te_mask = resolved.copy(); te_mask[:k] = False
        bc = _cont_baseline(C, cont_cols)
        for d, m in ((tr, tr_mask), (te, te_mask)):
            d["Xcont"].append(C[m]); d["ycont"].append(yc[m]); d["bcont"].append(bc[m])

    def cat(d):
        return {k: (np.concatenate(v) if v and any(len(a) for a in v) else np.empty((0,)))
                for k, v in d.items()}
    return cat(tr), cat(te), feat_cols, cont_cols


FIRE_SHARES = (0.20, 0.10, 0.05)


def _lift_at_share(score, y, share, base):
    """Hit rate and lift when the ``share`` of days with the highest score are
    flagged."""
    ok = np.isfinite(score)
    if ok.sum() == 0 or base <= 0:
        return np.nan, np.nan
    s, yy = score[ok], y[ok]
    nf = max(int(round(len(s) * share)), 1)
    top = np.argsort(-s, kind="stable")[:nf]
    hit = float(yy[top].mean())
    return hit, hit / base


def _eval_binary(model, X, y, baseline=None, shares=FIRE_SHARES):
    """AUC, calibration and lift of a yes/no model on the test rows, next to a
    trivial one-clue ``baseline`` score on the very same rows.

    Lift is measured by flagging the top ``share`` of days (20%, 10%, 5%) by the
    model's probability, and the same share by the baseline's score, so the two
    are compared like for like."""
    if len(y) == 0:
        return {"base_rate": np.nan, "n": 0, "rows": []}
    w = np.r_[model["intercept"], model["coef"]]
    p = M.predict_proba(w, X)
    base = float(y.mean())
    b = np.asarray(baseline, float) if baseline is not None else None
    rows = []
    for sh in shares:
        hit, lf = _lift_at_share(p, y, sh, base)
        row = {"share_fired": sh, "hit_rate": hit, "lift": lf,
               "min_prob": float(np.quantile(p, 1 - sh))}
        if b is not None:
            bh, bl = _lift_at_share(b, y, sh, base)
            row.update({"baseline_hit_rate": bh, "baseline_lift": bl})
        rows.append(row)
    out = {"base_rate": base, "n": int(len(y)), "auc": _auc(p, y),
           "mean_prob": float(p.mean()), "rows": rows}
    if b is not None:
        ok = np.isfinite(b)
        out["baseline_auc"] = _auc(b[ok], y[ok])
    return out


def _auc(p, y):
    p = np.asarray(p, float)
    y = np.asarray(y)
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    # average ranks for ties, so a coarse score is not flattered or penalised
    ranks = pd.Series(p).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _build_one(args):
    t, s, label_kw, sector_cut, full_feats = args
    return build_samples(t, s, _G["sector_closes"], _G["spy"], label_kw,
                         sector_cut=sector_cut, full_feats=full_feats)


_G: dict = {}


def run(tickers: list[str] | None = None, limit: int | None = 120, split_frac: float = 0.7,
        cut_date=None, l2: float = 2.0, label_kw: dict | None = None, save: bool = False,
        verbose: bool = True, jobs: int = 1):
    """Build samples, pool-train before one calendar cut date, test on and after
    it, print the scorecard, and (optionally) refit on ALL history and save the
    models for the app.

    ``cut_date`` defaults to the date at ``split_frac`` of the union of trading
    dates of the chosen stocks (about 2019 with the full universe)."""
    os.environ.setdefault("ATRADE_OFFLINE", "1")
    s = dict(DEFAULTS)
    label_kw = label_kw or {}
    tickers = tickers or _universe(limit)
    sector_closes = S.load_sector_closes()
    spy = S._close("SPY")
    cut = pd.Timestamp(cut_date) if cut_date is not None else calendar_cut(tickers, split_frac)
    window, purge_tb, purge_c = _purges(label_kw)
    if verbose:
        print(f"Loading {len(tickers)} stocks ...  calendar cut {cut.date()} "
              f"(purge {purge_tb} days tops/bottoms, {purge_c} days continuation)")
    _G.update(sector_closes=sector_closes, spy=spy)
    work = [(t, s, label_kw, cut, save) for t in tickers]
    samples = []
    if jobs and jobs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(jobs) as pool:
            it = pool.imap(_build_one, work, chunksize=2)
            for i, sm in enumerate(it):
                if sm is not None:
                    samples.append(sm)
                if verbose and (i + 1) % 25 == 0:
                    print(f"  {i + 1}/{len(tickers)} ({len(samples)} usable)", flush=True)
    else:
        for i, w in enumerate(work):
            sm = _build_one(w)
            if sm is not None:
                samples.append(sm)
            if verbose and (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(tickers)} ({len(samples)} usable)", flush=True)
    if verbose:
        print(f"{len(samples)} usable stocks.")
    tr, te, feat_cols, cont_cols = _stack(samples, cut, label_kw)

    report = {"n_stocks": len(samples), "feature_cols": feat_cols, "cont_cols": cont_cols,
              "cut_date": str(cut.date()), "purge_tb": purge_tb, "purge_cont": purge_c}
    if verbose:
        print(f"\nTops are judged only on days at a fresh {window}-day closing high, bottoms only on "
              f"fresh {window}-day lows ('candidate' days).\nBaseline = the trivial clue "
              f"close / highest of the previous {window} closes (lowest / close for bottoms); "
              f"for continuation, the untrained counter-trend pressure gauge.")
    models = {}
    for name, key, cols in (("top", "top", feat_cols), ("bottom", "bot", feat_cols),
                            ("continuation", "cont", cont_cols)):
        Xtr, ytr = tr[f"X{key}"], tr[f"y{key}"]
        Xte, yte, bte = te[f"X{key}"], te[f"y{key}"], te[f"b{key}"]
        if len(ytr) < 200 or ytr.sum() < 20:
            report[name] = {"error": "too few training events"}
            continue
        mdl = M.train_binary(Xtr, ytr, cols, l2=l2)
        ev = _eval_binary(mdl, Xte, yte, baseline=bte)
        report[name] = {"train": {"n": mdl["n"], "n_pos": mdl["n_pos"], "base_rate": mdl["base_rate"]},
                        "test": ev, "top_weights": _top_weights(mdl)}
        models[name] = mdl
        if verbose:
            _print_block(name, report[name])

    if save:
        # refit on ALL known history (train+test pooled) for production use,
        # with the whole-history sector choice (the "today" view).
        full = _stack(samples, None, label_kw, use_full=True)[0]
        stall_rate = _stall_rate(samples)
        all_day_rates = _all_day_rates(samples)
        for name, key, cols in (("top", "top", feat_cols), ("bottom", "bot", feat_cols),
                                ("continuation", "cont", cont_cols)):
            X, y = full[f"X{key}"], full[f"y{key}"]
            if len(y) >= 200 and y.sum() >= 20:
                mdl = M.train_binary(X, y, cols, l2=l2)
                if name == "continuation":
                    mdl["stall_rate"] = stall_rate
                else:
                    # the model answers "given a fresh window-day high (low), will it be the top
                    # (bottom)?"; base_rate is therefore the rate AMONG candidate days.
                    mdl["candidate_window"] = window
                    mdl["trained_on"] = f"candidate days (fresh {window}-day closing {'high' if name == 'top' else 'low'})"
                    mdl["base_rate_all_days"] = all_day_rates[name]
                wf = report.get(name, {}).get("test")
                if wf and "auc" in wf:
                    mdl["walk_forward"] = {
                        "cut_date": str(cut.date()), "n_stocks": len(samples), "n_test": wf["n"],
                        "test_base_rate": wf["base_rate"], "auc": wf["auc"],
                        "baseline_auc": wf.get("baseline_auc"),
                        "lift_top10": wf["rows"][1]["lift"],
                        "baseline_lift_top10": wf["rows"][1].get("baseline_lift"),
                    }
                fname = {"top": M.MODEL_FILE_TOP, "bottom": M.MODEL_FILE_BOTTOM,
                         "continuation": M.MODEL_FILE_CONT}[name]
                M.save_model(mdl, fname)
                if verbose:
                    print(f"saved {fname}  (n={mdl['n']}, events={mdl['n_pos']})")
    return report, models


def _all_day_rates(samples) -> dict:
    """Share of ALL known days (not only candidates) that are confirmed tops /
    bottoms - for context in the app."""
    out = {}
    for name, key in (("top", "is_top"), ("bottom", "is_bottom")):
        tot = pos = 0
        for sm in samples:
            y = sm[key].copy()
            y[sm["last_tb"] + 1:] = np.nan
            ok = np.isfinite(y)
            tot += int(ok.sum()); pos += int(np.nansum(y[ok]))
        out[name] = float(pos / tot) if tot else float("nan")
    return out


def _stall_rate(samples) -> float:
    """Share of trending days where neither barrier was hit in time (the trend
    stalled). Stored on the continuation model so the app can split the odds into
    continue / reverse / stall."""
    tot = stall = 0
    for sm in samples:
        if sm is None:
            continue
        cont = sm["cont"]
        ok = np.isfinite(cont)
        ok[sm["last_c"] + 1:] = False
        tot += int(ok.sum())
        stall += int((cont[ok] == FL.STALL).sum())
    return float(stall / tot) if tot else 0.08


def _top_weights(mdl, k=6):
    pairs = sorted(zip(mdl["features"], mdl["coef"]), key=lambda x: -abs(x[1]))
    return [(f, round(c, 3)) for f, c in pairs[:k]]


def _print_block(name, r):
    if "error" in r:
        print(f"\n[{name}] {r['error']}")
        return
    t = r["test"]
    f = lambda x, fmt: (fmt.format(x) if x is not None and np.isfinite(x) else "  -  ")
    print(f"\n[{name}]  train events={r['train']['n_pos']}/{r['train']['n']} "
          f"(base {r['train']['base_rate']:.1%})   test events/rows={int(round(t['base_rate'] * t['n']))}/{t['n']} "
          f"(base {t['base_rate']:.1%}, mean predicted {t.get('mean_prob', float('nan')):.1%})")
    print(f"  AUC  model {f(t.get('auc'), '{:.3f}')}   baseline {f(t.get('baseline_auc'), '{:.3f}')}")
    print("  flag top   model: hit-rate  lift (p>=)    baseline: hit-rate  lift")
    for row in t["rows"]:
        print(f"    {row['share_fired']:4.0%}        {f(row['hit_rate'], '{:.1%}'):>7}  {f(row['lift'], '{:.2f}x'):>6}"
              f" ({row['min_prob']:.2f})          {f(row.get('baseline_hit_rate'), '{:.1%}'):>7}  "
              f"{f(row.get('baseline_lift'), '{:.2f}x'):>6}")
    print("  strongest clues:", ", ".join(f"{f_}:{c:+.2f}" for f_, c in r["top_weights"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="max stocks from the universe (default: all with --save, else 120 for a quick scorecard)")
    ap.add_argument("--l2", type=float, default=2.0)
    ap.add_argument("--split-frac", type=float, default=0.7,
                    help="calendar cut at this fraction of the union of trading dates (default 0.7, about 2019)")
    ap.add_argument("--cut-date", default=None, help="explicit calendar cut date (YYYY-MM-DD); overrides --split-frac")
    ap.add_argument("--jobs", type=int, default=1, help="worker processes for loading stocks (default 1)")
    ap.add_argument("--save", action="store_true", help="refit on all history and save models for the app")
    args = ap.parse_args()
    # --save ships the app's models, so it must see the whole universe unless the
    # caller narrows it explicitly; a plain scorecard run stays capped at 120.
    limit = args.limit if args.limit is not None else (0 if args.save else 120)
    run(tickers=args.tickers, limit=limit, split_frac=args.split_frac, cut_date=args.cut_date,
        l2=args.l2, save=args.save, jobs=args.jobs)


if __name__ == "__main__":
    main()
