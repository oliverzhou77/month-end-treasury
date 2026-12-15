# Month-end Treasury effect

Treasuries tend to rally in the last few trading days of the month. Hartley and Schwarz (2019)
showed this on 1990 to 2018 data. I wanted to know whether it still holds after their sample
ends and whether it survives on prices I could trade, so I reran it through November 2026 and
repeated it on Treasury ETFs and Government of Canada bonds.

The write-up is [`memo/memo.pdf`](memo/memo.pdf), three pages.

## What I found

- The replication matches the paper. Average last-day excess returns are 3.0, 8.8 and 14.0bp at
  2, 5 and 10 years, against 3, 9 and 14bp published.
- From 2019 to 2026 the effect is still there out to 10 years. Yields fall about 1.1, 1.2 and
  0.75bp a day in the last three trading days at 2, 5 and 10 years, compared with 0.8, 0.9 and
  0.75bp before 2019.
- The 30-year is where it breaks. Since 2019 its effect is 0.3bp a day and not statistically
  different from zero, and in 2026 it is negative.
- On ETFs, after one cent per share in costs, SHY and IEF both have a Sharpe ratio of 0.89 since
  2019. TLT is at 0.48.
- On futures held contract by contract and rolled before first notice day, the Sharpe ratio
  since 2019 after one tick in costs is 0.69, 0.85, 0.71 and 0.52 for TU, FV, TY and WN.
- Canada's main domestic bond index rebalances daily, so it has no month-end extension. Its
  bonds still rally at month end, by less than the US before 2019 and by more at 10 years and
  beyond since.

![Yield move per day in the month-end window, by maturity](output/fig_dv01_by_maturity.png)

## Run it

    pip install -r requirements.txt
    python3 01_gsw.py
    python3 02_etf.py
    python3 03_canada.py
    python3 04_futures_first_pass.py
    python3 05_futures_by_contract.py    # needs Bloomberg data, see below
    python3 06_number_audit.py           # optional, also needs the Bloomberg data

The scripts are independent. Each one reads from `data/`, prints its tables and saves them to
`output/`. Together they take about a minute.

| Script | What it does | Memo |
| --- | --- | --- |
| `01_gsw.py` | Tie-out to the paper, effect by period and maturity, costs, curve trades, robustness | Table 1, Figure 1, sections 5 and 6 |
| `02_etf.py` | Same trade on SHY, IEF and TLT | Table 2 |
| `03_canada.py` | Canada against the US on the same sample, and what is left after removing the US move | Section 5 |
| `04_futures_first_pass.py` | Treasury futures on Yahoo front-contract prices | Not used in the memo |
| `05_futures_by_contract.py` | Treasury futures contract by contract, rolled before first notice day, from 1990 (WN from 2010) | Table 3 |
| `06_number_audit.py` | Breaks each memo number into its inputs (window average, other days, standard error, return and volatility behind each Sharpe) and runs side checks. Writes `output/audit/` | Checks only |
| `common.py` | Shared code for the curve, returns, regression and Sharpe ratio | |

`output/` also has a few results the memo does not quote, such as the cost sensitivity, refunding
months, the 5s30s steepener, the 10-year backtest and the correlation between ETF trades.

## Data

| File | Source | Sample used |
| --- | --- | --- |
| `feds200628.csv` | Federal Reserve, Gurkaynak-Sack-Wright zero curve | Feb 1990 to Nov 2026 |
| `etf_prices.csv` | Yahoo Finance, adjusted closes of SHY, IEF, TLT | Feb 2003 to Oct 2026 |
| `boc_yield_curves.csv` | Bank of Canada zero-coupon curves | Feb 1997 to Oct 2026 |
| `futures_prices.csv` | Yahoo Finance, front-contract closes of TU, FV, TY, US, UB | Oct 2000 to Nov 2026 |

`05_futures_by_contract.py` reads daily settlement prices and first notice days for each TU, FV,
TY and WN contract from `data/bloomberg/`. That data is licensed, so it is not in the repo. Its
results are saved in `output/futures_by_contract*.csv`.

The files in `data/` are the ones the memo was built on. `00_download.py` refreshes the Fed and
Yahoo files, but newer data moves the sample end and the last digits will stop matching.

## How things are measured

- The window is the last 3 trading days of the month. A trade goes in at the close of the
  fourth-to-last trading day and comes out at the last close.
- The first and last calendar months of each dataset are dropped because they may be partial.
- In-sample is 1990 to 2018, the paper's period. Out-of-sample is 2019 onward.
- The regression is daily return on a window dummy, with Newey-West standard errors and 5 lags.
- Sharpe ratios use every trading day, count days in cash as zero, and scale by sqrt(252).
- Zero-coupon returns include roll-down and subtract the 1-month GSW yield. The paper uses
  overnight GC repo.
- Costs are 0.25bp of yield per round trip on the fitted curve, one cent per share on ETFs and
  one tick on futures.

## What I would not trust yet

- The fitted curve is not a tradable price. The ETF results are the check on that.
- ETF costs are an assumption. Market impact and premiums to NAV are left out.
- Futures duration is a rolling regression on the fitted curve, not the cheapest-to-deliver DV01.
  The dates when the FV and TY ticks were halved are read off the settlement prices.
- `04_futures_first_pass.py` uses Yahoo series that are not back-adjusted, and a third of its
  windows end on first notice day. I do not rely on it. `05_futures_by_contract.py` replaces it.
- I picked the 5s30s steepener after looking at the data.
- I did not check the compounding convention of the Bank of Canada yields. The code treats them
  as continuously compounded.

## Reference

Hartley, J. and Schwarz, K. (2019), "Predictable End-of-Month Treasury Returns", Rodney L. White
Center for Financial Research working paper.
