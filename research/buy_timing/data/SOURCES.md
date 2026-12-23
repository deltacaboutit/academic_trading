# Downloaded public data (research/buy_timing/data/)

All files downloaded 2026-12-12 with plain HTTPS GET, saved unmodified. Treat as raw input.

| File | Series | URL | Coverage | Used in panel |
|---|---|---|---|---|
| VXVCLS.csv | CBOE S&P 500 3-Month Volatility Index (VIX3M, formerly VXV), daily close | https://fred.stlouisfed.org/graph/fredgraph.csv?id=VXVCLS | 2007-12-04 → 2026-12-10 | yes: `vix3m`, `vix_term` (same-day, it closes with the VIX) |
| BAA10Y.csv | Moody's Seasoned Baa Corporate Bond Yield minus 10-Year Treasury, daily, % | https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y | 1986-01-02 → 2026-12-10 | yes: `baa10y`, `baa10y_chg_20` (lagged 1 trading day) |
| AAA10Y.csv | Moody's Aaa minus 10-Year Treasury, daily, % | https://fred.stlouisfed.org/graph/fredgraph.csv?id=AAA10Y | 1983-01-03 → 2026-12-10 | no (kept for later work) |
| T10Y2Y.csv | 10-Year minus 2-Year Treasury constant maturity, daily, % | https://fred.stlouisfed.org/graph/fredgraph.csv?id=T10Y2Y | 1976-06-01 → 2026-12-11 | yes: `t10y2y` (lagged 1 trading day) |
| VIXCLS.csv | CBOE VIX close (FRED copy) | https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS | 1990-01-02 → 2026-12-10 | no: only a cross-check of `price_data/_VIX.parquet` (9 days differ by > 0.05, max 2.61) |
| CBOE_equitypc.csv | Cboe equity-option put/call volume ratio, daily | https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv | 2006-11-01 → 2019-10-04 (archive is frozen) | no: it stops in 2019, so it cannot cover Validation fully or Test at all |

Not usable: **ICE BofA US High Yield OAS (BAMLH0A0HYM2)** and other ICE BofA series. FRED now
serves only the last ~3 years of them (2023-12 → today) because of ICE licensing, so they were
not kept. BAA10Y is used as the long-history credit-spread proxy instead.

Terms: FRED data are free to download, but each series stays subject to its owner's copyright
(Moody's, CBOE); see the "Notes"/copyright line on each series' FRED page before any reuse
beyond private research. The Cboe file carries Cboe's own disclaimer and website terms (first line of the
file). This is a personal research project; do not redistribute the files.

Point-in-time: FRED daily rate series are published the next business morning, so the panel lags
BAA10Y and T10Y2Y by one trading day. FRED values can be revised; we have only today's vintage
(ALFRED would give vintages; not needed for market-priced series such as these, whose revisions
are rare).
