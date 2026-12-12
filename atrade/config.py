"""Settings for the tool.

Every number here comes from the framework design document unless it is
marked "tool choice". Users can change these on the Settings tab; changes are
saved to data/settings.json. On Streamlit Community Cloud (the free online
version) nothing is saved to disk: each visitor's changes last for their own
browser session only, so one visitor cannot change another's settings.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "prices"
SENTIMENT_DIR = DATA_DIR / "sentiment"
SETTINGS_FILE = DATA_DIR / "settings.json"
WATCHLIST_FILE = DATA_DIR / "watchlist.json"
# Streamlit Community Cloud runs apps from /mount/src. ATRADE_CLOUD=1 forces cloud mode (for testing).
ON_CLOUD = os.environ.get("ATRADE_CLOUD") == "1" or Path("/mount/src").is_dir()

DEFAULTS: dict = {
    # ---- Data -------------------------------------------------------------
    "history_years": 20,              # framework asks for at least 15 years
    # ---- Framework 1: cleaning -------------------------------------------
    "clean_window": 60,               # trailing window N for the 3-sigma check (tool choice)
    "clean_sigma": 3.0,
    "bad_quote_move": 0.25,           # one-day move that is reversed next day = bad quote (tool choice)
    "max_missing_share": 0.05,        # drop a stock if any year has >5% missing days
    # ---- Framework 3: trend ----------------------------------------------
    "mac_short": 10, "mac_long": 50,
    "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
    "mom_w": 12, "mom_signal": 9,
    "breakout_ws": [20, 50],
    "sma_ws": [10, 50, 200],
    "trend_state_days": 100,
    "trend_state_ma": 50,
    "trend_up_share": 0.70, "trend_down_share": 0.30,
    "filter_type": "time",            # none | price | time | wholeday
    "filter_price_x": 0.01,
    "filter_time_k": 1,
    "alexander_x": 0.05,              # benchmark only
    # ---- Framework 4a: zones ---------------------------------------------
    "zone_w": 50, "zone_x": 0.03, "zone_min_points": 2, "zone_start_days": 504,
    # ---- Framework 4b: patterns (window w per pattern, Table 5.2) ---------
    "w_hs": 7, "w_triple": 15, "w_double": 15, "w_wedge": 7, "w_flag": 3, "w_pennant": 2,
    "w_round": 10, "round_bounds": 0.3, "round_min_width": 15, "round_fit": 0.9,
    "flag_prior_days": 60,            # 'thor' in the book's FLAGS() code
    # Patterns added from PatternFinder 2.5 (not in the book; sources in patterns.py)
    "w_triangle": 7, "w_rect": 7,     # tool choice: same window as wedges, the closest book pattern
    "w_cup": 5,                       # tool choice: 5 days = O'Neil's shortest handle (1 week)
    "cup_min_days": 35, "cup_max_days": 325,       # O'Neil: cup lasts 7 to 65 weeks
    "cup_min_depth": 0.12, "cup_max_depth": 0.50,  # O'Neil: 12-33% deep, up to about 50% in weak markets
    "island_max_days": 10,            # Murphy: the second gap comes within days (PatternFinder 2.5's limit)
    "island_prior_days": 20,          # tool choice: first gap must reach a new 20-day closing high/low
    # ---- Framework 4c: gauges --------------------------------------------
    "rsi_w": 14, "rsi_low": 30, "rsi_high": 70,
    "bb_w": 20, "bb_k": 2.0,
    "roc_w": 12, "roc_train": 250, "roc_tp_w": 12,
    # ---- Framework 5: volume ---------------------------------------------
    "rv_days": 50, "rv_full": 1.5, "rv_half": 1.0,
    "use_volume_weights": True,
    # ---- Framework 6: sentiment ------------------------------------------
    "sp2_extreme": 5.0, "sp2_lookback": 10,
    # Squeeze Play II-A entry/exit thresholds and price-trigger days.
    # These used to be a single number (sp2_extreme) and a hard-coded 3-day
    # trigger. They are now separate so entry vs exit, and long vs short, can
    # be set independently. The defaults below reproduce the original
    # behaviour exactly (entry = exit = 5.0, both triggers = 3 days).
    "sp2a_entry": 5.0,            # fear/greed oscillator level needed to ENTER
    "sp2a_exit": 5.0,            # opposite-extreme level that EXITS the trade
    "sp2a_trig_long": 3,          # price-trigger days for LONG entries (close > prior N-day high)
    "sp2a_trig_short": 3,         # price-trigger days for SHORT entries (close < prior N-day low)
    "sp2a_max_loss": 0.10, "sp2a_trail_giveback": 0.50, "sp2a_trail_delay": 9,
    "sp2b_hold": 30,
    # Extended Squeeze Play II-A on long-history, market-wide sentiment
    # (the VIX, and the Cboe equity put/call ratio), added so the strategy can
    # be studied over 13-25 years instead of the ~5 months of per-stock options
    # data. The values below are the LEAST-BAD, most stable settings found by a
    # time-split tune/test sweep over all S&P 500 stocks (see
    # results/sentiment_tuning/). IMPORTANT: even at these settings the system
    # UNDERPERFORMS buy-and-hold in every period tested, so it NEVER votes in
    # the live Buy/Sell rating: it is always computed and back-tested only (a
    # "benchmark"), whether this switch is on or off. The switch is kept for
    # compatibility with saved settings; it does not make the system vote.
    "sp2a_extended_enable": False,
    "sp2a_vix_entry": 10.0, "sp2a_vix_exit": 2.0, "sp2a_vix_trig_long": 1, "sp2a_vix_trig_short": 10,
    "sp2a_pc_entry": 5.0,  "sp2a_pc_exit": 2.0,  "sp2a_pc_trig_long": 1,  "sp2a_pc_trig_short": 10,
    "vix_osc": [50, 100],             # framework allows 21/50 or 50/100
    "vix_trigger_days": 5,
    "tsunami_level": 10.0, "tsunami_hold": 30,
    "fastvol_level": 5.0,
    # ---- Framework 7: rating ---------------------------------------------
    "w_trend": 0.35, "w_reversal": 0.40, "w_sentiment": 0.25,
    "buy_cutoff": 0.40, "sell_cutoff": -0.40, "veto_level": 0.50,
    "live_days_indicator": 10,
    "live_days_zone": 10,
    "confirm_days": 2,
    "wt_pattern": 1.0, "wt_support": 1.0, "wt_resistance": 0.5, "wt_gauge": 0.5,
    "wt_sent_buy": 1.0, "wt_sent_sell": 0.5,
    "only_passed_rules": False,       # use only rules that passed the back-test
    "use_tuned_weights": False,       # use the weights tuned on training data (results/tuned_weights.json)
    "boot_B": 500,                    # artificial histories per null model in "Run full validation"
    "dtw_query_days": 61, "dtw_tau": 15.0, "dtw_band": 0, "dtw_top": 10,
    # ---- Framework 8: trade management -----------------------------------
    "stop_days": 2, "stop_loss": 0.04, "default_hold": 10,
    # ---- Framework 9: validation -----------------------------------------
    "holding_periods": [1, 2, 5, 10, 20, 40],
    "judge_period": 10,
    "cost_one_way": 0.0005,           # 0.05% per one-way trade (Hsu and Kuan)
    "spread_one_way": 0.0005,         # bid-ask estimate, half spread (tool choice)
    "split_train": 0.60, "split_valid": 0.20,
    "alpha": 0.05,
}


def load_settings() -> dict:
    s = copy.deepcopy(DEFAULTS)
    try:
        if not ON_CLOUD and SETTINGS_FILE.exists():
            saved = json.loads(SETTINGS_FILE.read_text())
            for k, v in saved.items():
                if k in s:
                    s[k] = v
    except Exception:
        pass
    return s


def save_settings(s: dict) -> None:
    if ON_CLOUD:
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_FILE.write_text(json.dumps(s, indent=2))


def load_watchlist() -> list[str]:
    try:
        if not ON_CLOUD and WATCHLIST_FILE.exists():
            return [t.upper() for t in json.loads(WATCHLIST_FILE.read_text())]
    except Exception:
        pass
    return ["AAPL", "MSFT", "IBM", "WMT", "GE"]


def save_watchlist(tickers: list[str]) -> None:
    if ON_CLOUD:
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    WATCHLIST_FILE.write_text(json.dumps([t.upper() for t in tickers], indent=2))
