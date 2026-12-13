"""Agent E: compact summaries of bt.evaluate tables plus extra diagnostics."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from research.buy_timing.lib import bt


def summarise(tab: pd.DataFrame, name: str) -> dict:
    r = {"name": name}
    for sp, s in (("Train", "tr"), ("Validation", "va")):
        for h in (20, 60, 120):
            for col, c in (("alpha_dd", "add"), ("t_alpha_dd", "tdd"), ("alpha", "a"), ("ex_spy", "xspy")):
                r[f"{s}{h}_{c}"] = bt.pick(tab, h, sp, col)
        r[f"{s}_n"] = bt.pick(tab, 60, sp, "n")
        r[f"{s}_months"] = bt.pick(tab, 60, sp, "n_months")
    return r


def _ensure_resid():
    out = bt._outcomes()
    if "resid60" not in out:
        beta = bt.load_panel(["beta_60"])["beta_60"].to_numpy(float)
        beta = np.where(np.isfinite(beta), np.clip(beta, -1, 4), 1.0)
        res = out["fwd_ret_60"].to_numpy(float) - beta * out["fwd_spy_60"].to_numpy(float)
        bucket = pd.cut(out["dd_252"], bt.DD_BUCKETS, labels=False)
        s = pd.Series(res)
        out["resid60"] = (s - s.groupby([out["date"].dt.year.to_numpy(), bucket.to_numpy()]).transform("mean")
                          ).astype("float32").to_numpy()
    if "sdbase60" not in out:
        bucket = pd.cut(out["dd_252"], bt.DD_BUCKETS, labels=False)
        for h in (20, 60, 120):
            out[f"sdbase{h}"] = out.groupby([out["date"], bucket])[f"fwd_ret_{h}"].transform("mean").astype("float32")
    return out


def extra(mask, h=60) -> dict:
    """alpha_dd as an equal-weight MONTHLY average (each month counts once, so crash months with many
    signals cannot dominate), alpha_sd = ret minus the mean ret of ALL stocks on the SAME DATE in the same
    dd_252 bucket (pure stock choice, no market timing), the share of signals in the 3 busiest months, and a beta-adjusted
    depth-matched alpha: (ret - beta_60 * SPY ret) minus the same residual's year x depth-bucket mean."""
    _ensure_resid()
    S = bt.signal_rows(mask)
    lab = bt._split_labels(S["date"], "uniform", h)
    r = {}
    for sp, c in (("Train", "tr"), ("Validation", "va")):
        T = S[(lab == sp) & S[f"fwd_ret_{h}"].notna().to_numpy()]
        if not len(T):
            continue
        ad = T[f"fwd_ret_{h}"] - T[f"fwd_dbase_{h}"]
        mon = T["date"].dt.to_period("M")
        m = ad.groupby(mon).mean()
        r[f"{c}{h}_add_mon"] = m.mean()
        r[f"{c}_top3m_share"] = mon.value_counts().iloc[:3].sum() / len(T)
        r[f"{c}_pos_months"] = (m > 0).mean()
        rb = T["resid60"].groupby(mon).mean()
        r[f"{c}60_badj"] = T["resid60"].mean()
        r[f"{c}60_badj_mon"] = rb.mean()
        r[f"{c}60_badj_t"] = bt.nw_tstat(rb.sort_index().to_numpy(), math.ceil(60 / 21) + 1)
        for hh in (20, 60, 120):
            T2 = S[(lab == sp) & S[f"fwd_ret_{hh}"].notna().to_numpy()]
            sd = (T2[f"fwd_ret_{hh}"] - T2[f"sdbase{hh}"])
            ms = sd.groupby(T2["date"].dt.to_period("M")).mean()
            r[f"{c}{hh}_sd"] = sd.mean()
            r[f"{c}{hh}_sd_t"] = bt.nw_tstat(ms.sort_index().to_numpy(), math.ceil(hh / 21) + 1)
    return r


def show(R: pd.DataFrame, extra_cols=()):
    cols = ["name", "tr_n", "tr20_add", "tr60_add", "tr60_tdd", "tr120_add", "tr60_a", "va_n", "va20_add",
            "va60_add", "va60_tdd", "va120_add", "va60_a"] + [c for c in extra_cols if c in R]
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(R[cols].round(4).to_string())
