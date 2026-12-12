"""Agent C: survivorship-free ETF version. Rotate among the 9 original sector SPDRs during SPY
corrections. Decision at the close of t (features through t), entry at the open of t+1, exit at the
close of t+h. Train + Validation only (signal dates <= last purged date before Test)."""
import numpy as np
import pandas as pd
from research.buy_timing.lib import bt
from research.buy_timing.scripts.C_common import RES, episodes, etf_close, last_dev_date, split_of
from research.buy_timing.lib import panel as _panel

ROOT = _panel.ROOT
SEC9 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]


def px(sym, col):
    s = pd.read_parquet(ROOT / "price_data" / f"{sym}.parquet", columns=[col])[col]
    s.index = pd.to_datetime(s.index)
    return s.astype(float)


C = pd.DataFrame({s: px(s, "Close") for s in SEC9 + ["SPY"]}).dropna()
O = pd.DataFrame({s: px(s, "Open") for s in SEC9 + ["SPY"]}).reindex(C.index)
idx = C.index
spy = C["SPY"]
pk = np.zeros(len(idx), int)
v = spy.values
for i in range(len(idx)):
    lo = max(0, i - 251)
    w = v[lo:i + 1]
    pk[i] = lo + (len(w) - 1 - np.argmax(w[::-1]))
spy_dd = v / v[pk] - 1
rel_peak = (C[SEC9].values / C[SEC9].values[pk]) - (1 + spy_dd)[:, None]   # sector return since SPY peak minus SPY's
mom252 = C[SEC9].pct_change(252).values
ret20 = C[SEC9].pct_change(20).values


def fwd(i, h):
    """Forward returns from open i+1 to close i+h for the 9 sectors and SPY."""
    if i + h >= len(idx):
        return None
    return C.iloc[i + h].values / O.iloc[i + 1].values - 1


def evaluate(dates, label):
    rows = []
    last = last_dev_date()
    for d in dates:
        if d > last:
            continue
        i = idx.get_loc(d)
        for rk_name, score in (("decline_RS", rel_peak[i]), ("mom252", mom252[i]), ("ret20", ret20[i])):
            if np.isnan(score).any():
                continue
            order = np.argsort(-score)
            top, bot = order[:3], order[-3:]
            r = {"set": label, "date": d.date(), "split": split_of(d), "ranker": rk_name,
                 "top": ",".join(SEC9[k] for k in top), "bottom": ",".join(SEC9[k] for k in bot)}
            for h in (20, 60, 120):
                f = fwd(i, h)
                if f is None:
                    continue
                sec, s = f[:9] - 0.002, f[9]
                r[f"top_ex_spy_{h}"] = sec[top].mean() - s
                r[f"bot_ex_spy_{h}"] = sec[bot].mean() - s
                r[f"ew9_ex_spy_{h}"] = sec.mean() - s
                r[f"top_m_bot_{h}"] = sec[top].mean() - sec[bot].mean()
            rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = []
    for thr in (-0.10, -0.15):
        trig, _ = episodes(spy, thr)
        out.append(evaluate(trig, f"trigger{int(thr*100)}"))
    # every 20 trading days while SPY is >= 10% below its 252-day high
    cand = [idx[i] for i in range(0, len(idx), 20) if spy_dd[i] <= -0.10]
    out.append(evaluate(pd.DatetimeIndex(cand), "in_correction_every20d"))
    # unconditional reference: every 20 trading days, all dates
    out.append(evaluate(pd.DatetimeIndex(idx[252::20]), "all_dates_every20d"))
    D = pd.concat(out, ignore_index=True)
    D.to_csv(RES / "etf_rotation_events.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    agg = []
    for (st, sp, rk), g in D.groupby(["set", "split", "ranker"], sort=False):
        r = {"set": st, "split": sp, "ranker": rk, "n_dates": len(g)}
        for h in (20, 60, 120):
            x = g[f"top_m_bot_{h}"].dropna()
            r[f"top_ex_spy_{h}"] = g[f"top_ex_spy_{h}"].mean()
            r[f"bot_ex_spy_{h}"] = g[f"bot_ex_spy_{h}"].mean()
            r[f"TmB_{h}"] = x.mean()
            r[f"TmB_pos_{h}"] = f"{(x > 0).sum()}/{len(x)}"
            r[f"t_TmB_{h}"] = bt.nw_tstat(x.to_numpy(), int(np.ceil(h / 20))) if len(x) > 5 else np.nan
        agg.append(r)
    A = pd.DataFrame(agg)
    A.to_csv(RES / "etf_rotation_summary.csv", index=False, float_format="%.5f")
    print(A.round(4).to_string())
    print(D[D.set == "trigger-10"][["date", "split", "ranker", "top", "bottom", "top_m_bot_60", "top_m_bot_120"]].round(3).to_string())
