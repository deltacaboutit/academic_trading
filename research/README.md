# research/ — experiments kept apart from the production engine

Nothing in `atrade/` or `app.py` imports anything from this folder, and the test
suite does not touch it. Code here may **read** from `atrade/` (for example the
time split and the Reality Check in `atrade/validation.py`), but it never changes
the live rating.

| Folder / file | What it is |
| --- | --- |
| `ACCURACY_REVIEW.md` | A ranked review of the production engine for anything that makes signals, ratings or back-tests less accurate (Part A of the Dec 2026 review). |
| `raw_return_timing/` | The study "can a long-only timing rule beat buy-and-hold on raw return, out of sample, after costs?" (Part B). Start with `raw_return_timing/FINDINGS.md`. |

To re-run the timing study (it takes about 30 seconds):

```
python research/raw_return_timing/run_study.py
python research/raw_return_timing/robustness.py
```

Both need numpy, pandas, scipy and pyarrow, the files in `price_data/`, and the
bond and T-bill files in `raw_return_timing/data/` (downloaded from Yahoo Finance and
FRED on 2026-12-11).
