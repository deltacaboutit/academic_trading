"""Agent C: freeze the F3 model (one LightGBM fit on all purged Train rows of the RS-bottom universe,
identical to C_model.py's Validation fit) and provide build_masks() for the Alpha Detective.
build_masks() only BUILDS signals for every date (Train, Validation and Test); it evaluates nothing."""
import numpy as np
import lightgbm as lgb
from research.buy_timing.scripts import C_model as M
from research.buy_timing.scripts.C_common import RES

MODEL_PATH = RES / "F3_lgb_frozen.txt"
F3_CUT = 0.07815925031900406


def freeze():
    end = M.purge_end("2017-01-01")
    tr = M.U & (M.dates <= np.datetime64(end))
    mdl = M.fit_lgb(tr)
    mdl.booster_.save_model(str(MODEL_PATH))
    va = M.U & (M.dates >= np.datetime64("2017-01-01")) & (M.dates <= np.datetime64("2021-06-30"))
    old = np.load(RES / "model_lgb_pred.npy")
    new = mdl.predict(M.X[va])
    print("max |diff| vs saved Validation predictions:", float(np.nanmax(np.abs(old[va] - new))))


def build_masks():
    """Boolean arrays aligned to bt.load_panel() rows, for ALL dates. F3 uses the frozen model for every
    row from 2017 on (Validation and Test); Train-period F3 rows use the expanding-window predictions."""
    import pandas as pd
    P = M.P
    tix = P["tix"].to_numpy()
    rk252 = pd.read_parquet(M.bt.PANEL_PATH, columns=["date", "ret_252"]).groupby("date")["ret_252"].rank(pct=True)
    d60 = P["dd_60"].to_numpy()
    d60p = np.r_[np.nan, d60[:-1]]
    d60p[tix < 1] = np.nan
    F1 = (P["spy_dd_252"].to_numpy() <= -0.10) & (rk252.to_numpy() >= 0.8)
    F2 = (d60 <= -0.15) & (d60p > -0.15) & (P["sec_ret_60"].to_numpy() >= -0.02) & (P["spy_dd_252"].to_numpy() > -0.05)
    pred = np.load(RES / "model_lgb_pred.npy").astype(float)
    late = M.U & (M.dates >= np.datetime64("2017-01-01"))
    booster = lgb.Booster(model_file=str(MODEL_PATH))
    pred[late] = booster.predict(M.X[late])
    F3 = M.U & (np.nan_to_num(pred, nan=-9) >= F3_CUT)
    return {"F1_correction_momentum_leaders": F1, "F2_fell_alone_calm_market": F2, "F3_RSB_model_top20": F3}


if __name__ == "__main__":
    freeze()
    m = build_masks()
    from research.buy_timing.scripts.C_finalists import FIN
    for k in m:
        pre = M.dates <= np.datetime64("2021-06-30")
        print(k, "rows:", int(m[k].sum()), "| identical to finalist mask before Test:",
              bool((m[k][pre] == FIN[k][pre]).all()))
