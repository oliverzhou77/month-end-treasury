# Month-end Treasury effect

Code and data behind the memo in `memo/memo.pdf`. It replicates Hartley and Schwarz (2019),
"Predictable End-of-Month Treasury Returns", extends the sample to 2026, and checks the result
on Treasury ETFs and on Government of Canada bonds.

## Run

    pip install -r requirements.txt
    python 01_gsw.py
    python 02_etf.py
    python 03_canada.py
    python 04_futures_first_pass.py

Each script reads from `data/`, prints its tables and writes them to `output/`. The scripts do
not depend on each other, and together they take about a minute.

## What produces what

| Memo item | Script | Output file |
| --- | --- | --- |
| Summary, ETF Sharpe ratios; Table 2 | `02_etf.py` | `etf_results.csv` |
| Tie-out to the paper (3.0 / 8.8 / 14.0bp) | `01_gsw.py` | `gsw_tieout.csv` |
| Table 1, GSW yield move and net Sharpe | `01_gsw.py` | `gsw_eom_by_period.csv`, `gsw_costs.csv` |
| 30-year effect negative in 2026 | `01_gsw.py` | `gsw_eom_by_period.csv` |
| DV01-neutral 2s10s trade | `01_gsw.py` | `gsw_curve_trades.csv` |
| Figure 1 | `01_gsw.py` | `fig_dv01_by_maturity.png` |
| Canada against the US, residual effect, spread trade | `03_canada.py` | `canada_vs_us.csv`, `canada_residual.csv`, `canada_trades.csv` |
| Robustness checks | `01_gsw.py` | `gsw_robustness.csv` |
| Futures on Yahoo front-contract series (next steps) | `04_futures_first_pass.py` | `futures_first_pass.csv`, `futures_5s30s.csv` |

Other files in `output/` (cost sensitivity, refunding months, the 5s30s steepener, the 10-year
backtest, ETF trade correlations) are extra results that the memo does not quote.

## Data

| File | Source | Used sample |
| --- | --- | --- |
| `feds200628.csv` | Federal Reserve, Gurkaynak-Sack-Wright zero curve | Feb 1990 to Nov 2026 |
| `etf_prices.csv` | Yahoo Finance, adjusted closes of SHY, IEF, TLT (downloaded 18 Nov 2026) | Feb 2003 to Oct 2026 |
| `boc_yield_curves.csv` | Bank of Canada zero-coupon curves | Feb 1997 to Oct 2026 |
| `futures_prices.csv` | Yahoo Finance, front-contract closes of TU, FV, TY, US, UB | Oct 2000 to Nov 2026 |

`00_download.py` refreshes the Fed and Yahoo files. Newer data moves the sample end, so the
numbers will no longer match the memo to the last digit.

## Conventions

- The window is the last 3 trading days of the month. A trade enters at the close of the
  fourth-to-last trading day and exits at the last close.
- The first and last calendar months of every dataset are dropped, since they may be partial.
- "in" is 1990 to 2018, the paper's sample. "out" is 2019 onward.
- Regressions are returns on a window dummy with Newey-West standard errors, 5 lags.
- Sharpe ratios use every trading day, with days in cash as zero, times sqrt(252).
- Zero-coupon returns include roll-down and are net of the 1-month GSW yield. The paper uses
  overnight GC repo.

## Known limits

- The futures script uses Yahoo front-contract series that are not back-adjusted, and a third of
  its windows end on first notice day. Treat it as a first pass.
- ETF costs are an assumed one cent per share. Market impact and premiums to NAV are not modelled.
- The 5s30s steepener was picked after looking at the data.
- The compounding convention of the Bank of Canada yields was not checked. The code treats them
  as continuously compounded.

## Reference

Hartley, J. and Schwarz, K. (2019), "Predictable End-of-Month Treasury Returns", Rodney L. White
Center for Financial Research working paper.
